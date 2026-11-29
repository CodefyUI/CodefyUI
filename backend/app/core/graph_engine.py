from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import copy
import functools
import inspect
import logging
import threading
import traceback
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from ..config import settings
from .advisories import emit_advisory
from .backward_pass import (
    attach_retain_grad,
    capture_grads,
    run_backward,
    select_backward_target,
    zero_module_grads,
)
from .error_handling import (
    NodeOOMError,
    current_cuda_device,
    is_out_of_memory,
    memory_digest,
    release_cached_memory,
)
from .error_hints import classify_error, describe_inputs
from .execution_context import (
    INTERRUPTED_KEY,
    ArtifactSignal,
    CancellationError,
    DroppedSignal,
    EventOutbox,
    ExecutionContext,
    MetricSignal,
    ProgressSignal,
)
from .device_utils import DEVICE_PARAM_OPTIONS, DEVICE_PATTERN
from .node_base import BaseNode, ParamType
from .node_registry import registry
from .param_defaults import fill_missing_params
from .run_output_store import CaptureAlias  # noqa: F401 -- defined there (#789), named here
from .seeding import SEED_SPACE, deterministic_scope, seed_rngs
from .step_trace import Step
from .type_system import is_compatible

logger = logging.getLogger(__name__)


class GraphValidationError(Exception):
    pass


@dataclass(frozen=True)
class MalformedPreset:
    """A graph-owned ``presets[]`` entry that does not parse, kept by name (#541).

    The graph's own definition of a preset wins over an installed one of the
    same name. Skipping an entry the ``PresetDefinition`` model refuses -- no
    ``nodes``, an exposed param with no ``display_name``, an edge with no
    handle -- handed the name to the installed definition without a word: the
    run executed a definition the graph never meant, and the SECRET walks
    scrubbed by it, so a key the graph's own definition calls SECRET reached
    the stored run copy. A field the installed registry defaults in a preset
    file (``category``, ``description``, ``tags``, ``exposed_*``) the model
    defaults the same way, so leaving one out does not make an entry
    unreadable.

    Deliberately NOT a :class:`PresetDefinition` and without its fields, like
    :class:`MalformedSubgraph`: whatever looks a name up in a fallback has to
    notice it, rather than expand it or fall through to the registry.
    """

    name: str
    #: The first thing the model says is wrong, as ``<field path>: <message>``,
    #: whitespace-collapsed and length-capped like :class:`MalformedSubgraph`.
    error: str

    def refusal(self, node_id: str) -> str:
        """What validation, a run and an export say about a node that uses it."""
        return (
            f"Preset '{self.name}' is in this graph but could not be read, so "
            f"node {node_id} cannot be expanded: {self.error}"
        )


def _first_parse_error(exc: Exception) -> str:
    """The first reason a model refused an entry, as ``<field path>: <message>``."""
    try:
        first = exc.errors()[0]  # type: ignore[attr-defined]
        location = ".".join(str(part) for part in first.get("loc", ()))
        message = str(first.get("msg", ""))
        reason = f"{location}: {message}" if location else message
    except Exception:
        reason = str(exc)
    reason = " ".join(reason.split())
    return reason[:300] + " ..." if len(reason) > 300 else reason


def build_preset_fallback(presets: Any) -> dict:
    """Map preset_name -> PresetDefinition for graph-embedded presets (ID6).

    Accepts PresetDefinition objects or plain dicts (json.loads output).

    An entry that does not parse is not a definition, but it is not dropped
    either (#541): it is kept under its name as a :class:`MalformedPreset`.
    The graph owns that name, so an installed preset of the same name must not
    stand in for it:

    - validation, a run and an export refuse a graph that REFERENCES the name
      -- a node of that type at the top level, in a block, or nested in
      another preset -- naming the preset and the first parse error
      (:func:`expand_presets`, :func:`validate_graph`);
    - every SECRET walk in ``secret_params`` treats the name as unknown and
      withholds every value such a node carries from durable copies, whatever
      an installed definition declares;
    - an entry no node references stays ignored, so a stray entry still never
      breaks a run. ``/save``, ``/validate`` and ``/export`` are stricter:
      their request model parses every entry, so any entry that does not
      parse is a 422 there, referenced or not.

    An entry with no usable name cannot be referenced, so it is dropped. A
    parsable definition wins over a broken one with the same name, whichever
    order the two arrive in.
    """
    from ..schemas.models import PresetDefinition

    out: dict[str, Any] = {}
    for p in presets or []:
        try:
            model = p if isinstance(p, PresetDefinition) else PresetDefinition(**p)
        except Exception as exc:
            name = p.get("preset_name") if isinstance(p, dict) else None
            if (
                isinstance(name, str) and name
                and not isinstance(out.get(name), PresetDefinition)
            ):
                out[name] = MalformedPreset(name, _first_parse_error(exc))
            continue
        out[model.preset_name] = model
    return out


def unreadable_preset_reached(
    preset_name: str,
    preset_fallback: dict | None,
) -> MalformedPreset | None:
    """The unreadable preset a ``preset:<name>`` node would run into, if any.

    The name itself, or a preset its definition nests, to the depth budget
    :func:`prepare_executable_graph` gives expansion. Expansion refuses the
    first one it reaches; this finds it BEFORE expansion so validation can
    name the node the user can see, and agree with the run.
    """
    from .preset_registry import preset_registry

    fallback = preset_fallback or {}
    seen: set[str] = set()
    frontier: deque[tuple[str, int]] = deque([(preset_name, 1)])
    while frontier:
        name, depth = frontier.popleft()
        if name in seen:
            continue
        seen.add(name)
        owned = fallback.get(name)
        if isinstance(owned, MalformedPreset):
            return owned
        definition = owned or preset_registry.get(name)
        if definition is None or depth >= 10:
            continue
        internal_nodes = (
            definition.get("nodes", [])
            if isinstance(definition, dict)
            else definition.nodes
        )
        for internal in internal_nodes:
            internal_type = str(
                (internal.get("type") if isinstance(internal, dict)
                 else internal.type) or ""
            )
            if internal_type.startswith("preset:"):
                frontier.append((internal_type[len("preset:"):], depth + 1))
    return None


def unreadable_preset_errors(
    nodes: list[dict],
    edges: list[dict],
    *,
    preset_fallback: dict | None = None,
    subgraphs: Any = None,
) -> list[str]:
    """The lines :func:`validate_graph` gives cards of unreadable presets.

    The same cards, in the same words, and nothing else: every preset card
    standing once block instances are inlined the way validation inlines
    them -- at the top level, inside blocks, and through the presets a card
    nests -- that reaches a preset the graph carries but cannot read.

    For a caller that must refuse such a graph BEFORE another check. The
    publish route's secret gate counts every value of such a card as a
    secret, ordinary settings included, so running it first asked the user to
    clear real settings and named the actual fault only on the next attempt.
    """
    nodes, edges = drop_notes(nodes, edges)
    if any(subgraph_id_of(node.get("type", "")) is not None for node in nodes):
        try:
            nodes, edges, _ = expand_subgraphs_deep(
                nodes, edges, build_subgraph_index(subgraphs)
            )
        except GraphValidationError:
            # Validation reports the block's own fault and goes on with the
            # unexpanded graph; so does this.
            pass
    errors: list[str] = []
    for node in nodes:
        node_type = str(node.get("type", ""))
        if not node_type.startswith("preset:"):
            continue
        unreadable = unreadable_preset_reached(
            node_type[len("preset:"):], preset_fallback)
        if unreadable is not None:
            errors.append(unreadable.refusal(node["id"]))
    return errors


def expand_presets(
    nodes: list[dict],
    edges: list[dict],
    preset_fallback: dict | None = None,
    *,
    output_aliases: dict[tuple[str, str], tuple[str, str]] | None = None,
) -> tuple[list[dict], list[dict], dict[str, str]]:
    """Expand preset nodes into their sub-graph of real nodes.

    Returns (expanded_nodes, expanded_edges, internal_to_preset_map).
    internal_to_preset_map maps internal node IDs to the preset node ID they came from.

    ``preset_fallback`` (ID6) contains definitions owned by the graph. A graph
    definition wins a same-name collision with the installed registry, so the
    graph keeps the meaning it had when it was saved.

    ``output_aliases``, when given, receives ``(preset node, exposed output)
    -> (internal node, internal port)`` for every card expanded, so a run can
    answer for the card's ports with what its internals captured (#553).

    A TRIGGER edge into a card becomes one trigger per inner root, as a
    trigger into a block with no ``triggerTargets`` does, and an edge the
    card cannot carry is refused before anything is expanded (#561) -- see
    :func:`_preset_card_refusals`.
    """
    from .preset_registry import preset_registry

    expanded_nodes: list[dict] = []
    expanded_edges: list[dict] = list(edges)
    internal_to_preset: dict[str, str] = {}

    for node in nodes:
        node_type: str = node.get("type", "")
        if not node_type.startswith("preset:"):
            expanded_nodes.append(node)
            continue

        preset_name = node_type[len("preset:"):]
        owned = (preset_fallback or {}).get(preset_name)
        if isinstance(owned, MalformedPreset):
            # The graph owns the name: an installed definition must not run
            # in its place (#541).
            raise GraphValidationError(owned.refusal(node["id"]))
        preset = owned or preset_registry.get(preset_name)
        if not preset:
            raise GraphValidationError(f"Unknown preset: {preset_name}")

        preset_node_id = node["id"]
        internal_params = node.get("data", {}).get("internalParams", {})
        # An edge this card cannot carry is refused before anything is
        # expanded, in the words validation uses (#561). It used to be left
        # naming the card after the card's nodes had replaced it.
        refusals = _preset_card_refusals(
            preset_node_id, preset_name, preset, expanded_edges)
        if refusals:
            raise GraphValidationError(refusals[0])

        # Build a map of exposed port name -> internal node:port
        input_map: dict[str, tuple[str, str]] = {}
        for ep in preset.exposed_inputs:
            full_id = f"{preset_node_id}__{ep.internal_node}"
            input_map[ep.name] = (full_id, ep.internal_port)

        output_map: dict[str, tuple[str, str]] = {}
        for ep in preset.exposed_outputs:
            full_id = f"{preset_node_id}__{ep.internal_node}"
            output_map[ep.name] = (full_id, ep.internal_port)
        if output_aliases is not None:
            for name, internal in output_map.items():
                output_aliases[(preset_node_id, name)] = internal

        # Add internal nodes with unique IDs
        for internal_node in preset.nodes:
            full_id = f"{preset_node_id}__{internal_node.id}"
            # Merge default params with user overrides
            params = dict(internal_node.params)
            if internal_node.id in internal_params:
                params.update(internal_params[internal_node.id])
            expanded_nodes.append({
                "id": full_id,
                "type": internal_node.type,
                "position": node.get("position", {"x": 0, "y": 0}),
                "data": {"params": params},
            })
            internal_to_preset[full_id] = preset_node_id

        # Add internal edges with remapped IDs
        for internal_edge in preset.edges:
            expanded_edges.append({
                "source": f"{preset_node_id}__{internal_edge.source}",
                "target": f"{preset_node_id}__{internal_edge.target}",
                "sourceHandle": internal_edge.sourceHandle,
                "targetHandle": internal_edge.targetHandle,
            })

        # Remap external edges connected to this preset node. A trigger into
        # the card becomes one copy per inner root, the nodes nothing inside
        # the card feeds: "start this card" read the way a block whose
        # interface names no trigger targets reads it (#561). Every other end
        # on the card names an exposed port; the check above refused the rest.
        roots = [f"{preset_node_id}__{root}" for root in _inner_roots(preset)]
        new_edges = []
        for edge in expanded_edges:
            new_edge = dict(edge)
            # Remap edges where this preset is the target
            if edge.get("target") == preset_node_id:
                # A trigger keeps naming the card until it is fanned out
                # below, once its source is remapped like any edge's (#561).
                if edge.get("type", "data") != "trigger":
                    new_edge["target"], new_edge["targetHandle"] = input_map[
                        edge.get("targetHandle", "")]
            # Remap edges where this preset is the source
            if edge.get("source") == preset_node_id:
                new_edge["source"], new_edge["sourceHandle"] = output_map[
                    edge.get("sourceHandle", "")]
            # A trigger into the card: one copy per inner root (#561).
            if (
                edge.get("target") == preset_node_id
                and edge.get("type", "data") == "trigger"
            ):
                for position, root in enumerate(roots):
                    fanned = dict(new_edge)
                    fanned["id"] = f"{edge.get('id', 'trigger')}#{position}"
                    fanned["target"] = root
                    new_edges.append(fanned)
                continue
            new_edges.append(new_edge)
        expanded_edges = new_edges

    return expanded_nodes, expanded_edges, internal_to_preset


# ── Subgraphs (core#137) ─────────────────────────────────────────────────
#
# A subgraph is a reusable block of graph that lives in the graph file's own
# ``subgraphs`` list. The canvas shows one ``subgraph:<id>`` INSTANCE node per
# use; every instance of the same id shares one definition, which is the whole
# reuse win over a preset that was flattened once at drop time.
#
# Nothing below this point in the engine knows subgraphs exist. Expansion runs
# as a pre-pass in ``prepare_executable_graph`` and hands back the same
# ``internal node -> container node`` map preset expansion produces, so
# reachability retention, status roll-up and the exporter's grouping treat a
# subgraph instance exactly as they already treat a preset node -- with one
# difference nesting forces: that map is a CHAIN, not a lookup table, so
# anything asking "which box does this node live in?" has to walk it. See
# :func:`outermost_container`.

SUBGRAPH_TYPE_PREFIX = "subgraph:"

#: Flattened inner ids are ``<instance id>/<inner id>``. The separator is not
#: a legal character in a Python identifier, and every place that turns a node
#: id into one already sanitizes (``codegen._slug``, ``checkpoints._safe_part``),
#: so a flattened id never reaches generated code or a file name as-is.
#:
#: What it does NOT give is an injective flattening. Instance ``x`` holding an
#: inner node called ``a/b``, and instance ``x/a`` holding an inner node called
#: ``b``, both produce ``x/a/b``. Editor-made ids are UUIDs and cannot collide
#: this way, but Import JSON, plugin-created nodes and hand-edited files are
#: unconstrained -- so :func:`expand_subgraphs` refuses a duplicate expanded id
#: by name instead of letting one of the two nodes silently disappear.
SUBGRAPH_SEPARATOR = "/"

#: Same budget preset nesting gets. A definition that (transitively) contains
#: itself is rejected BEFORE this by :func:`check_subgraph_recursion`, with a
#: message naming the loop; the budget is the backstop for pathological depth.
MAX_SUBGRAPH_DEPTH = 10


def subgraph_id_of(node_type: Any) -> str | None:
    """``"subgraph:blk"`` -> ``"blk"``; anything else -> ``None``."""
    text = str(node_type or "")
    if text.startswith(SUBGRAPH_TYPE_PREFIX):
        return text[len(SUBGRAPH_TYPE_PREFIX):]
    return None


@dataclass(frozen=True)
class MalformedSubgraph:
    """A ``subgraphs`` entry that does not parse, remembered by id.

    Dropping the entry is still right for a definition nobody instantiates --
    that is what keeps stale data in a graph file from breaking a run. But
    dropping it WITHOUT A TRACE made the next message a lie: an instance that
    referenced it was told ``Unknown subgraph: d``, sending the user to look
    for a definition sitting right there in the file. Keeping the id and the
    reason lets :func:`expand_subgraphs` say what actually happened.

    Deliberately NOT a :class:`SubgraphDefinition` and deliberately without a
    ``nodes`` attribute: anything that walks the index has to notice it rather
    than quietly expand an empty block.
    """

    id: str
    #: Whitespace-collapsed and length-capped, because it is quoted into an
    #: error line that :func:`prepare_executable_graph` joins with "; " before
    #: raising. (:func:`validate_graph` returns its errors as an unjoined
    #: ``list[str]``; the join is on the raise path, not the report path.)
    error: str


def build_subgraph_index(subgraphs: Any) -> dict:
    """Map subgraph id -> definition for a graph's own ``subgraphs``.

    Mirrors :func:`build_preset_fallback`: accepts model objects or plain
    dicts (``json.loads`` output). An entry that does not parse is NOT
    expandable, but it is not forgotten either -- it is recorded as a
    :class:`MalformedSubgraph` so that an unreferenced bad definition still
    cannot break a run, while a REFERENCED one is reported as broken instead
    of missing. A definition that is genuinely absent is caught later, by
    name, in :func:`expand_subgraphs`.
    """
    from ..schemas.models import SubgraphDefinition

    out: dict[str, Any] = {}
    for raw in subgraphs or []:
        try:
            model = (
                raw
                if isinstance(raw, SubgraphDefinition)
                else SubgraphDefinition(**raw)
            )
        except Exception as exc:
            sid = (
                raw.get("id")
                if isinstance(raw, dict)
                else getattr(raw, "id", None)
            )
            # An entry with no usable id cannot be referenced by name either,
            # so there is nothing a later message could say about it.
            # A parsable definition wins over a broken one with the same id,
            # whichever order the two arrive in.
            if sid and not isinstance(out.get(str(sid)), SubgraphDefinition):
                reason = " ".join(str(exc).split())
                if len(reason) > 300:
                    reason = reason[:300] + " ..."
                out[str(sid)] = MalformedSubgraph(str(sid), reason)
            continue
        if model.id:
            out[model.id] = model
    return out


def duplicate_node_id_errors(nodes: list[dict]) -> list[str]:
    """One line per id the graph carries more than once, in first-seen order.

    Wording matches :func:`expand_subgraphs`' same-origin refusal exactly,
    because it IS the same fault: nothing about a boundary is involved, and a
    message mentioning expansion would send the user to the wrong place.

    Lives outside expansion because expansion is not always reached --
    :func:`expand_subgraphs_deep` returns early for a graph with no instances
    -- and "the graph is only checked for duplicate ids when it happens to
    contain a block" is not a rule anyone could have predicted.
    """
    seen: set[str] = set()
    reported: set[str] = set()
    errors: list[str] = []
    for node in nodes:
        node_id = node.get("id", "")
        if node_id in seen and node_id not in reported:
            reported.add(node_id)
            errors.append(
                f"Duplicate node id: the node '{node_id}' appears more "
                "than once"
            )
        seen.add(node_id)
    return errors


def preset_subgraph_errors(
    nodes: list[dict],
    preset_fallback: dict | None = None,
) -> list[str]:
    """One line per preset node whose definition names a subgraph instance.

    A preset is PORTABLE -- it outlives the graph it was made from and can be
    dropped into any other -- while a subgraph id is graph-LOCAL, resolved
    only against the file's own ``subgraphs`` list. A preset carrying a
    ``subgraph:<id>`` node is therefore a reference that is meaningless
    everywhere except in the one graph it came from, and even there it does
    not work: expansion runs subgraphs BEFORE presets and never revisits, so
    the instance the preset unpacks reaches the executor unexpanded. Before
    this check, validate answered ``{"valid": true}`` and the run died with
    ``Unknown subgraph: leaf`` for a definition sitting right there in the
    file -- both of the disagreements this feature set out to remove, at
    once.

    Refused rather than supported: making the expansion loop alternate would
    "work" in the source graph and then break the moment the preset was used
    anywhere else, which is a worse failure than this one. ``/api/presets/
    create`` refuses to build such a preset in the first place; this catches
    the ones that arrive in a file's own ``presets[]``.

    Reported (not raised) so it can join validate's other findings, and
    computed BEFORE expansion so the message can name the preset node the
    user can actually see.
    """
    from .preset_registry import preset_registry

    errors: list[str] = []
    for node in nodes:
        node_type = str(node.get("type", ""))
        if not node_type.startswith("preset:"):
            continue
        preset_name = node_type[len("preset:"):]
        preset = (
            (preset_fallback or {}).get(preset_name)
            or preset_registry.get(preset_name)
        )
        # An unreadable graph-owned definition has nothing to walk, and the
        # node using it is refused by name elsewhere (#541).
        if preset is None or isinstance(preset, MalformedPreset):
            continue
        internal_nodes = (
            preset.get("nodes", [])
            if isinstance(preset, dict)
            else preset.nodes
        )
        offenders: set[str] = set()
        for internal in internal_nodes:
            internal_type = (
                internal.get("type", "")
                if isinstance(internal, dict)
                else internal.type
            )
            if subgraph_id_of(internal_type) is not None:
                internal_id = (
                    internal.get("id", "")
                    if isinstance(internal, dict)
                    else internal.id
                )
                offenders.add(str(internal_id))
        if offenders:
            errors.append(
                f"Preset '{preset_name}' contains subgraph instance(s) "
                f"{', '.join(sorted(offenders))} (node {node.get('id', '')}). "
                "A preset is portable and a subgraph id is local to one "
                "graph, so the reference cannot travel with it -- expand the "
                "block before creating the preset."
            )
    return errors


def check_subgraph_recursion(
    index: dict,
    roots: Iterable[str] | None = None,
) -> None:
    """Raise if any definition (transitively) instantiates itself.

    A recursive definition would expand forever. Exhausting
    :data:`MAX_SUBGRAPH_DEPTH` would also stop it, but with a message that
    names nothing; this one names the loop, which is the only way a user can
    find the edit that caused it.

    ``roots`` scopes the scan to the definitions a particular graph actually
    instantiates. Without it EVERY entry in the index is scanned, and one
    stale self-referential definition -- data the run never touches -- refuses
    the whole run. Omitting it keeps that whole-index behaviour, which is all
    a caller holding an index but no graph can ask for.
    """
    state: dict[str, int] = {}  # 0 = on stack, 1 = cleared
    path: list[str] = []

    def visit(sid: str) -> None:
        if state.get(sid) == 1:
            return
        if state.get(sid) == 0:
            loop = path[path.index(sid):] + [sid]
            raise GraphValidationError(
                "Subgraph recursion: "
                + " -> ".join(loop)
                + " (a subgraph cannot contain itself)"
            )
        state[sid] = 0
        path.append(sid)
        # A :class:`MalformedSubgraph` has no ``nodes`` to walk. It cannot
        # close a loop, and an instance that references it is refused by name
        # in :func:`expand_subgraphs`, so there is nothing to say here.
        for node in getattr(index[sid], "nodes", None) or ():
            child = subgraph_id_of(node.type)
            if child is not None and child in index:
                visit(child)
        path.pop()
        state[sid] = 1

    scan = list(index) if roots is None else list(dict.fromkeys(roots))
    for sid in scan:
        # A root naming a definition the index does not have is not this
        # function's problem -- ``expand_subgraphs`` reports it as unknown.
        if sid in index:
            visit(sid)


def _inner_roots(definition: Any) -> list[str]:
    """Inner nodes nothing else inside the definition feeds.

    Where a trigger into a container goes when nothing names its targets:
    a block instance whose interface declares no ``triggerTargets`` (see
    :func:`expand_subgraphs`) and, since #561, every preset card (see
    :func:`expand_presets`). Both definitions have ``.nodes[].id`` and
    ``.edges[].target``.
    """
    fed: set[str] = {
        edge.target
        for edge in definition.edges
        if edge.target
    }
    return [node.id for node in definition.nodes if node.id not in fed]


def _preset_card_refusals(
    card_id: str,
    preset_name: str,
    definition: Any,
    edges: Iterable[dict],
) -> list[str]:
    """One line per fault in the edges touching one preset card (#561).

    Expansion replaces the card with its inner nodes, so every edge on the
    card has to land somewhere inside it:

    * a TRIGGER into the card starts the card's inner roots, so a card with
      no root cannot be started -- a definition with no nodes, or one whose
      every node is fed by another node inside it;
    * any other edge into the card has to land on an input the definition
      exposes, and every edge out of it, a trigger included, has to leave
      from an exposed output. The rule and the words are the ones
      :func:`expand_subgraphs` gives a block.

    :func:`expand_presets` raises the first line and :func:`validate_graph`
    reports them all (through :func:`preset_card_errors`), so the two say
    the same thing about the same fault. Only the card's own definition is
    read: a card nested inside it is checked when expansion reaches it, at
    run time, not by validation.
    """
    from .validation_issues import validation_issue

    exposed_inputs = {port.name for port in definition.exposed_inputs}
    exposed_outputs = {port.name for port in definition.exposed_outputs}
    lines: list[str] = []
    triggered = False
    for edge in edges:
        if edge.get("source") == card_id:
            handle = edge.get("sourceHandle", "")
            if handle not in exposed_outputs:
                lines.append(validation_issue(
                    "preset_output_not_exposed",
                    (
                        f"Edge sources output port '{handle}' which preset "
                        f"'{preset_name}' does not expose (node {card_id})"
                    ),
                    node_id=card_id, port=handle, preset=preset_name,
                ))
        if edge.get("target") != card_id:
            continue
        if edge.get("type", "data") == "trigger":
            triggered = True
            continue
        handle = edge.get("targetHandle", "")
        if handle not in exposed_inputs:
            lines.append(validation_issue(
                "preset_input_not_exposed",
                (
                    f"Edge targets input port '{handle}' which preset "
                    f"'{preset_name}' does not expose (node {card_id})"
                ),
                node_id=card_id, port=handle, preset=preset_name,
            ))
    if triggered and not _inner_roots(definition):
        if definition.nodes:
            lines.append(validation_issue(
                "preset_triggered_all_fed",
                (
                    f"Node {card_id} is triggered, but preset '{preset_name}' has "
                    "no node to start: every node inside it is fed by another "
                    "node inside it"
                ),
                node_id=card_id, preset=preset_name,
            ))
        else:
            lines.append(validation_issue(
                "preset_triggered_empty",
                (
                    f"Node {card_id} is triggered, but preset '{preset_name}' has "
                    "no node to start: it has no nodes"
                ),
                node_id=card_id, preset=preset_name,
            ))
    # Two edges on one port the card does not expose are one fault.
    return list(dict.fromkeys(lines))


def preset_card_errors(
    nodes: list[dict],
    edges: list[dict],
    preset_fallback: dict | None = None,
) -> list[str]:
    """The lines :func:`expand_presets` would refuse these cards with (#561).

    For :func:`validate_graph`, which never expands a card: every preset
    card whose definition can be read, checked against the edges touching
    it by :func:`_preset_card_refusals`. A card whose preset is unknown or
    unreadable is skipped; validation already names it for that.
    """
    from .preset_registry import preset_registry

    errors: list[str] = []
    for node in nodes:
        node_type = str(node.get("type", ""))
        if not node_type.startswith("preset:"):
            continue
        preset_name = node_type[len("preset:"):]
        # Looked up the way expansion looks it up: the graph's own
        # definition first, and an unreadable one never falls through to
        # an installed preset of the same name (#541).
        owned = (preset_fallback or {}).get(preset_name)
        if isinstance(owned, MalformedPreset):
            continue
        definition = owned or preset_registry.get(preset_name)
        if definition is None:
            continue
        errors.extend(
            _preset_card_refusals(node["id"], preset_name, definition, edges)
        )
    return errors


def dangling_trigger_errors(nodes: list[dict], edges: list[dict]) -> list[str]:
    """One line per missing node a trigger edge names (#561).

    A trigger edge from a node that is gone still made its target an entry
    point, so the run started there as if something had triggered it, and
    one to a node that is gone triggered nothing, without a word. A data
    edge with a missing end is refused already ("Edge references missing
    node").

    Each line names the missing node, not the edge. Expansion copies a
    trigger into a container once per node it starts, under new ids, and
    bypass moves one off a muted node to the nodes after it; the missing
    end stays the same through all of that, so the line does too -- in
    :func:`validate_graph` and in the closing validation of a run, which
    sees the expanded graph. Copies of one edge give one line.
    """
    from .validation_issues import validation_issue

    # The edge is in the file and nowhere on the canvas, which draws no edge
    # whose node is gone, so the canvas has nothing to delete: the line sends
    # the user to the file. Each line is about the end that IS on the canvas.
    present = {node.get("id") for node in nodes}
    errors: list[str] = []
    for edge in edges:
        if edge.get("type", "data") != "trigger":
            continue
        source, target = edge.get("source"), edge.get("target")
        if source not in present:
            errors.append(validation_issue(
                "trigger_source_missing",
                (
                    f"A trigger edge comes from node '{source}', which is not in "
                    "the graph -- remove the edge from the graph file"
                ),
                node_id=target, source=source,
            ))
        if target not in present:
            errors.append(validation_issue(
                "trigger_target_missing",
                (
                    f"A trigger edge goes to node '{target}', which is not in "
                    "the graph -- remove the edge from the graph file"
                ),
                node_id=source, target=target,
            ))
    return list(dict.fromkeys(errors))


def _is_data_edge(edge: dict) -> bool:
    """A wire that carries a value: not a Start trigger, by type or by handle."""
    return (
        edge.get("type", "data") != "trigger"
        and (edge.get("sourceHandle") or "") != "trigger"
        and (edge.get("targetHandle") or "") != "__trigger"
    )


def multiple_source_errors(nodes: list[dict], edges: list[dict]) -> list[str]:
    """One line per data input fed by more than one wire (#562, #658).

    A data input takes one source. Several used to merge by edge order: the
    run, and the exported script after it, read whichever wire came last in
    the file, which nothing on the canvas shows -- moving one wire could
    change the value while the picture stayed the same. Choosing between
    sources is a Switch's job, and the editor's quick-fix puts one in.

    Run on the graph a run executes: after block expansion, so several
    outside wires into one block input are caught at the inner port they
    feed, and before bypass, which would silently keep one of them. A
    trigger is control flow and the ``__trigger`` handle takes one from
    every Start that runs the card, so trigger wires do not count.
    """
    from .validation_issues import validation_issue

    present = {node.get("id") for node in nodes}
    sources: dict[tuple[str, str], list[str]] = {}
    for edge in edges:
        if not _is_data_edge(edge) or edge.get("target") not in present:
            continue
        key = (edge["target"], edge.get("targetHandle") or "")
        sources.setdefault(key, []).append(edge.get("source", ""))

    errors: list[str] = []
    for (target, port), from_ids in sources.items():
        if len(from_ids) < 2:
            continue
        named = ", ".join(from_ids)
        errors.append(validation_issue(
            "multiple_sources",
            (
                f"Input '{port}' on node {target} has {len(from_ids)} wires "
                f"(from {named}); an input takes one -- keep one wire, or "
                "choose between them with a Switch"
            ),
            node_id=target, port=port, sources=from_ids, count=len(from_ids),
        ))
    return errors


def expand_subgraphs(
    nodes: list[dict],
    edges: list[dict],
    index: dict,
    *,
    output_aliases: dict[tuple[str, str], tuple[str, str]] | None = None,
) -> tuple[list[dict], list[dict], dict[str, str]]:
    """Inline one level of ``subgraph:<id>`` instance nodes.

    Returns ``(nodes, edges, internal_to_instance)`` -- the same triple shape
    :func:`expand_presets` returns, so callers can merge the two maps.
    ``output_aliases`` is filled the way :func:`expand_presets` fills it, with
    ``(instance, interface output) -> (inner node, inner port)``.

    Boundary rules
    --------------
    * A DATA edge into the instance is retargeted at the inner node/port the
      interface's matching input names; a data edge out of it is re-sourced
      from the matching output. An edge naming a port the interface does not
      declare is an error, not a silently dropped edge -- dropping it is how
      a preset run turns into a confusing "missing required input" further
      downstream.
    * A TRIGGER edge into the instance is REPLICATED to every inner node in
      ``interface.triggerTargets``. Collapse records exactly the inner nodes
      that had a trigger edge before it ran, so the expanded graph has the
      same entry points -- which is what makes collapse/expand produce the
      same run. When the interface declares none (a hand-written definition,
      or an instance the user wired Start into after collapsing), the trigger
      fans out to the inner ROOTS instead, which is the only reading of
      "start this block" that reaches every one of its sources.
    * Params ride along verbatim from the definition. v1 has no per-instance
      overrides, so two instances of one subgraph are byte-identical blocks.

    Every id the flattened graph ends up with is claimed exactly once. Two
    ids that flatten to the same string (see :data:`SUBGRAPH_SEPARATOR`) are
    refused here, naming both contributors, because the alternative is that
    one of the two nodes disappears and the run dies much later in
    ``topological_levels`` -- reporting a cycle that does not exist, purely
    because its node count no longer matches the graph's.
    """
    expanded_nodes: list[dict] = []
    expanded_edges: list[dict] = list(edges)
    internal_to_instance: dict[str, str] = {}
    #: expanded id -> human description of what produced it.
    origin_of: dict[str, str] = {}

    def claim(node_id: str, origin: str) -> None:
        previous = origin_of.get(node_id)
        if previous == origin:
            # Not a flattening collision at all -- the graph itself carries the
            # id twice. Saying "after subgraph expansion" would send the user
            # looking at a boundary that has nothing to do with it.
            raise GraphValidationError(
                f"Duplicate node id: {origin} appears more than once"
            )
        if previous is not None:
            raise GraphValidationError(
                f"Duplicate node id after subgraph expansion: '{node_id}' is "
                f"produced by both {previous} and {origin}. Ids are flattened "
                f"to '<instance>{SUBGRAPH_SEPARATOR}<inner node>', so rename "
                f"one of them so the two cannot meet."
            )
        origin_of[node_id] = origin

    for node in nodes:
        sid = subgraph_id_of(node.get("type", ""))
        if sid is None:
            # ``.get`` because a node dict with no id is a broken graph, not a
            # crash: a KeyError here would turn a reportable fault into a 500.
            outer_id = node.get("id", "")
            claim(outer_id, f"the node '{outer_id}'")
            expanded_nodes.append(node)
            continue

        instance_id = node["id"]
        # Claimed like any other id even though the instance node itself does
        # NOT survive expansion. Skipping it let two instances share one id
        # whenever their definitions had disjoint inner ids: nothing collided,
        # the run exited clean, and the second block's boundary edges -- which
        # address the id, not the node -- were consumed by the first, so it
        # contributed nothing and nothing said so. The docstring's "every id
        # the flattened graph ends up with is claimed exactly once" was true
        # only because the instance id was consumed rather than kept.
        claim(instance_id, f"the node '{instance_id}'")
        if not sid:
            # ``subgraph:`` with nothing after it. ``subgraph_id_of`` answers
            # "" -- a real answer, not None -- so the node IS an instance, of
            # nothing. Named on its own terms: "Unknown subgraph:  (node x)",
            # with a blank where the id should be, is not actionable.
            raise GraphValidationError(
                f"Node {instance_id} has type '{SUBGRAPH_TYPE_PREFIX}' but "
                "names no subgraph"
            )
        definition = index.get(sid)
        if isinstance(definition, MalformedSubgraph):
            raise GraphValidationError(
                f"Subgraph '{sid}' is in this graph but could not be read, so "
                f"node {instance_id} cannot be expanded: {definition.error}"
            )
        if definition is None:
            raise GraphValidationError(
                f"Unknown subgraph: {sid} (node {instance_id})"
            )

        # Drop the notes inside a block: `drop_notes` runs on the top level
        # only, so a note in a definition expanded as a node to run --
        # "Unknown node type: note", a trigger fanned out to it, a block of
        # notes alone that did not count as empty. The canvas keeps a note
        # written inside a block (since phase 4B), and an imported or
        # hand-edited file can carry one too. Into a copy,
        # because every instance of the block reads this one definition.
        note_ids = {
            inner.id for inner in definition.nodes if inner.type == NOTE_NODE_TYPE
        }
        if note_ids:
            definition = definition.model_copy(update={
                "nodes": [
                    inner for inner in definition.nodes if inner.id not in note_ids
                ],
                "edges": [
                    inner_edge for inner_edge in definition.edges
                    if inner_edge.source not in note_ids
                    and inner_edge.target not in note_ids
                ],
                "interface": definition.interface.model_copy(update={
                    "triggerTargets": [
                        target for target in definition.interface.triggerTargets
                        if target not in note_ids
                    ],
                }),
            })

        prefix = f"{instance_id}{SUBGRAPH_SEPARATOR}"
        inner_ids = {inner.id for inner in definition.nodes}

        input_map: dict[str, tuple[str, str]] = {}
        for port in definition.interface.inputs:
            input_map[port.port] = (f"{prefix}{port.innerNode}", port.innerPort)
        output_map: dict[str, tuple[str, str]] = {}
        for port in definition.interface.outputs:
            output_map[port.port] = (f"{prefix}{port.innerNode}", port.innerPort)
        if output_aliases is not None:
            for name, inner_port in output_map.items():
                output_aliases[(instance_id, name)] = inner_port

        trigger_targets = [
            target for target in definition.interface.triggerTargets
        ]
        unknown_targets = [t for t in trigger_targets if t not in inner_ids]
        if unknown_targets:
            raise GraphValidationError(
                f"Subgraph '{sid}' declares trigger target(s) that are not in "
                f"it: {', '.join(sorted(unknown_targets))} (node {instance_id})"
            )
        if not trigger_targets:
            trigger_targets = _inner_roots(definition)

        for inner in definition.nodes:
            claim(
                f"{prefix}{inner.id}",
                f"the node '{inner.id}' inside instance '{instance_id}'",
            )
            expanded_nodes.append({
                "id": f"{prefix}{inner.id}",
                "type": inner.type,
                # Inner positions are the definition's own layout. Nothing in
                # execution reads them; keeping them truthful means an
                # expanded graph dumped for debugging still looks like the
                # block the user drew.
                "position": dict(inner.position),
                "data": copy.deepcopy(inner.data),
            })
            internal_to_instance[f"{prefix}{inner.id}"] = instance_id

        for inner_edge in definition.edges:
            expanded_edges.append({
                "id": f"{prefix}{inner_edge.id}",
                "source": f"{prefix}{inner_edge.source}",
                "target": f"{prefix}{inner_edge.target}",
                "sourceHandle": inner_edge.sourceHandle,
                "targetHandle": inner_edge.targetHandle,
                "type": inner_edge.type,
            })

        new_edges: list[dict] = []
        for edge in expanded_edges:
            is_trigger = edge.get("type", "data") == "trigger"
            touches_target = edge.get("target") == instance_id
            touches_source = edge.get("source") == instance_id
            if not touches_target and not touches_source:
                new_edges.append(edge)
                continue

            if is_trigger and touches_target:
                if not definition.nodes:
                    # subgraph_triggered_empty (#604): with no node there is
                    # no target and no root, and the loop below would drop
                    # the trigger without a word. A non-empty block with no
                    # root has a loop inside, which validation names instead.
                    from .validation_issues import validation_issue

                    label = definition.name or sid
                    raise GraphValidationError(validation_issue(
                        "subgraph_triggered_empty",
                        (
                            f"Node {instance_id} is triggered, but subgraph "
                            f"'{label}' has no node to start: it has no nodes"
                        ),
                        node_id=instance_id, subgraph=label,
                    ))
                for position, inner_id in enumerate(trigger_targets):
                    fanned = dict(edge)
                    fanned["id"] = f"{edge.get('id', 'trigger')}#{position}"
                    fanned["target"] = f"{prefix}{inner_id}"
                    new_edges.append(fanned)
                continue

            new_edge = dict(edge)
            if touches_target:
                handle = edge.get("targetHandle", "")
                if handle not in input_map:
                    raise GraphValidationError(
                        f"Edge targets input port '{handle}' which subgraph "
                        f"'{sid}' does not expose (node {instance_id})"
                    )
                new_edge["target"], new_edge["targetHandle"] = input_map[handle]
            if touches_source:
                handle = edge.get("sourceHandle", "")
                if handle not in output_map:
                    raise GraphValidationError(
                        f"Edge sources output port '{handle}' which subgraph "
                        f"'{sid}' does not expose (node {instance_id})"
                    )
                new_edge["source"], new_edge["sourceHandle"] = output_map[handle]
            new_edges.append(new_edge)
        expanded_edges = new_edges

    return expanded_nodes, expanded_edges, internal_to_instance


def expand_subgraphs_deep(
    nodes: list[dict],
    edges: list[dict],
    index: dict,
    *,
    output_aliases: dict[tuple[str, str], tuple[str, str]] | None = None,
) -> tuple[list[dict], list[dict], dict[str, str]]:
    """Expand nested subgraph instances until none are left.

    Recursion is refused up front by name; the depth budget is only reached
    by a definition chain genuinely more than :data:`MAX_SUBGRAPH_DEPTH` deep.

    Every "is there anything to expand?" test below asks ``is not None``, not
    truthiness. ``subgraph_id_of("subgraph:")`` answers ``""`` -- an instance
    of nothing -- and a truthiness test skips it here while
    :func:`validate_graph` still treats it as a valid opaque container, so the
    graph validates clean and dies at run time.
    """
    # Before the early return below, so a duplicate id is refused for every
    # graph rather than only for one that happens to contain a block.
    duplicates = duplicate_node_id_errors(nodes)
    if duplicates:
        raise GraphValidationError("; ".join(duplicates))
    instance_ids = [
        sid
        for sid in (subgraph_id_of(n.get("type", "")) for n in nodes)
        if sid is not None
    ]
    if not instance_ids:
        # Nothing to EXPAND, so nothing further to check: a graph carrying
        # definitions it no longer instantiates still runs.
        return nodes, edges, {}
    # Scoped to what this graph actually uses. Scanning the whole index would
    # let one stale self-recursive definition -- unreachable from every
    # instance here -- refuse a run that never touches it.
    check_subgraph_recursion(index, roots=instance_ids)
    internal_to_instance: dict[str, str] = {}
    for _ in range(MAX_SUBGRAPH_DEPTH):
        if not any(
            subgraph_id_of(n.get("type", "")) is not None for n in nodes
        ):
            return nodes, edges, internal_to_instance
        nodes, edges, mapping = expand_subgraphs(
            nodes, edges, index, output_aliases=output_aliases
        )
        internal_to_instance.update(mapping)
    if any(subgraph_id_of(n.get("type", "")) is not None for n in nodes):
        raise GraphValidationError(
            f"Subgraph nesting exceeds the maximum depth of {MAX_SUBGRAPH_DEPTH}"
        )
    return nodes, edges, internal_to_instance


def outermost_container(node_id: str, mapping: dict[str, str]) -> str | None:
    """Resolve ``internal node -> container`` transitively. ``None`` if free.

    The map :func:`prepare_executable_graph` returns is a CHAIN as soon as
    subgraphs nest: an instance ``blk`` holding an instance ``nest`` holding
    node ``mul`` produces ``{'blk/nest': 'blk', 'blk/nest/mul': 'blk/nest'}``.
    A single ``mapping.get(node_id)`` therefore answers ``blk/nest`` -- an id
    that existed only between two expansion passes, that no client can
    resolve to anything on the canvas -- while ``blk``, the box the user is
    actually watching, is never named at all.

    Walks the map rather than splitting on :data:`SUBGRAPH_SEPARATOR`, so an
    instance whose OWN id contains a separator resolves to itself instead of
    to whatever precedes its first slash.

    A malformed map that points at itself, or in a ring, stops at the first
    id seen twice. Nothing here is worth hanging a run for.
    """
    container = mapping.get(node_id)
    if container is None:
        return None
    seen = {node_id}
    while container not in seen:
        seen.add(container)
        parent = mapping.get(container)
        if parent is None:
            break
        container = parent
    return container


def containers_between(node_id: str, mapping: dict[str, str]) -> list[str]:
    """The containers nested between a node and its outermost one (#559).

    Innermost first, the outermost itself left out: ``blk/nest/mul`` under
    ``{'blk/nest/mul': 'blk/nest', 'blk/nest': 'blk'}`` gives
    ``['blk/nest']``. Walks the chain as :func:`outermost_container` does,
    stopping at the first id seen twice.
    """
    chain: list[str] = []
    seen = {node_id}
    container = mapping.get(node_id)
    while container is not None and container not in seen:
        seen.add(container)
        chain.append(container)
        container = mapping.get(container)
    return chain[:-1]


# ── Bypass / mute (core#128) ─────────────────────────────────────────────
#
# A node the user has bypassed on the canvas carries ``data.bypassed = True``.
# It is not executed; instead every one of its output ports forwards the value
# that arrived on the first type-compatible input port, so downstream nodes see
# the graph as if the bypassed node were not there. This mirrors ComfyUI's
# Ctrl+B, and — like ComfyUI — the match is made on the node's own DECLARED
# port types, positionally, first match wins.
#
# Resolution happens once, structurally: `resolve_bypass` removes the node and
# rewires its outgoing edges to whatever fed the matched input. Everything
# downstream of that (reachability, validation, topological order, the Python
# exporter) therefore needs no bypass awareness at all — it simply never sees
# the node.

BYPASS_KEY = "bypassed"


def _is_bypassed(node: dict) -> bool:
    data = node.get("data")
    return bool(data.get(BYPASS_KEY)) if isinstance(data, dict) else False


def _type_name(data_type: Any) -> str:
    """Readable port type for an error message, enum or bare string."""
    return str(getattr(data_type, "value", data_type))


@dataclass(frozen=True)
class BypassLink:
    """One resolved pass-through: ``node_id.output`` came from ``source``.

    ``source`` is the nearest NON-bypassed producer, so a chain of bypassed
    nodes collapses to the value's real origin. Collected for the Python
    exporter, which comments each bypass with the assignment it stands in for.
    """

    node_id: str
    node_type: str
    output: str
    input: str
    source: str
    source_handle: str


@dataclass
class BypassResolution:
    """Result of :func:`resolve_bypass` — a graph with no bypassed nodes left.

    ``nodes``/``edges`` are the SAME objects that went in when the graph has
    no bypassed node, so the overwhelmingly common case costs one scan and no
    allocation.
    """

    nodes: list[dict]
    edges: list[dict]
    errors: list[str] = field(default_factory=list)
    links: list[BypassLink] = field(default_factory=list)
    #: ``(target_id, target_handle) -> bypassed node id`` for every edge the
    #: resolution DROPPED because the bypass had nothing to forward. Lets the
    #: resulting "Missing required input" name the mute that caused it, rather
    #: than pointing at a port the user never touched.
    dropped: dict[tuple[str, str], str] = field(default_factory=dict)


def resolve_bypass(nodes: list[dict], edges: list[dict]) -> BypassResolution:
    """Remove bypassed nodes, forwarding each output from a matching input.

    Port matching rule (ComfyUI's, spelled out): for output port ``o``, the
    forwarded input is the FIRST declared input ``i`` with
    ``is_compatible(i.data_type, o.data_type)``.

    ``is_compatible`` is deliberately WIDER than the issue's literal "same
    DataType": it is the very predicate the edge validator uses, so an input
    the bypass forwards can only produce an edge validation would already have
    accepted (ANY absorbs everything; IMAGE flows into TENSOR). Requiring
    strict equality would refuse pass-throughs the graph could legally have
    been wired with in the first place. Then:

    * matched input is wired  -> every edge leaving ``o`` is re-pointed at
      whatever fed ``i`` (recursively, so chains of bypassed nodes collapse);
    * matched input is empty  -> the edges leaving ``o`` are dropped, and the
      downstream node reports the missing input like any unconnected port;
    * no compatible input     -> an error naming the incompatibility, because
      silently dropping the edge would hide a wiring mistake.

    Incoming TRIGGER edges are re-pointed at the first non-bypassed node the
    bypassed one feeds, so bypassing an entry point does not silently leave
    the graph with none.

    Never raises. Callers decide what an error means: ``validate_graph``
    reports it, ``prepare_executable_graph`` refuses to run.
    """
    bypassed = {n["id"]: n for n in nodes if _is_bypassed(n)}
    if not bypassed:
        return BypassResolution(nodes, edges)

    errors: list[str] = []
    links: list[BypassLink] = []

    # Imported lazily: api_contract imports find_entry_points from THIS module,
    # so a top-level import would close a cycle. One source of truth beats
    # re-spelling the two type names here.
    from .api_contract import GRAPH_INPUT_TYPE, GRAPH_OUTPUT_TYPE

    # Three kinds of bypassed node are left in place rather than resolved:
    #
    #  - a preset instance, whose ports come from the preset definition and
    #    whose body is expanded elsewhere. Refused loudly (the canvas does not
    #    offer bypass on presets; a hand-edited file might).
    #  - a GraphInput / GraphOutput, which declares the graph's I/O CONTRACT.
    #    `derive_contract` and `check_wiring` scan the raw graph, so silently
    #    deleting one here would leave a published app advertising an output
    #    the run cannot produce. GraphOutput is the sharp case: it declares no
    #    output ports at all, so nothing would ever call `_forward` on it and
    #    no pass-through error would fire. Refused for the same reason presets
    #    are — bypass has no meaning for a node that IS the signature.
    #  - an unregistered node type, whose ports cannot be read at all. Left
    #    alone so the caller reports "Unknown node type", which is the real
    #    problem, instead of a confusing pass-through complaint.
    contract_types = (GRAPH_INPUT_TYPE, GRAPH_OUTPUT_TYPE)
    active: dict[str, dict] = {}
    for node_id, node in bypassed.items():
        node_type = str(node.get("type", ""))
        if node_type.startswith("preset:"):
            errors.append(f"Bypass is not supported on preset node {node_id}")
        elif node_type in contract_types:
            errors.append(
                f"Bypass is not supported on {node_type} node {node_id}: it "
                "declares the graph's I/O contract"
            )
        elif registry.get(node_type) is not None:
            active[node_id] = node
        # else: unregistered type — left in place on purpose (see above).
    if not active:
        return BypassResolution(nodes, edges, errors)

    # One edge per input handle: validate_graph and prepare_executable_graph
    # refuse more (#658), before and independent of this map.
    incoming: dict[tuple[str, str], tuple[str, str]] = {}
    data_out: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        if edge.get("type", "data") != "data":
            continue
        incoming[(edge["target"], edge.get("targetHandle", ""))] = (
            edge["source"],
            edge.get("sourceHandle", ""),
        )
        data_out[edge["source"]].append(edge["target"])

    ports: dict[str, tuple[list, list]] = {}

    def _ports(node_id: str) -> tuple[list, list]:
        if node_id not in ports:
            node = active[node_id]
            node_cls = registry.get(node["type"])
            params = node.get("data", {}).get("params", {})
            ports[node_id] = (
                node_cls.define_inputs_dynamic(params),
                node_cls.define_outputs_dynamic(params),
            )
        return ports[node_id]

    resolved: dict[tuple[str, str], tuple[str, str] | None] = {}

    def _forward(node_id: str, out_port: str) -> tuple[str, str] | None:
        """The (source, handle) a bypassed output forwards, or None.

        The memo is seeded with ``None`` BEFORE recursing, which doubles as
        the cycle guard: bypassed nodes wired in a ring re-enter, short-circuit
        to ``None``, and the recursion terminates. Note that validate_graph
        will NOT go on to report that cycle — the nodes forming it no longer
        exist by then. Every edge leaving the ring is simply dropped, so what
        the user sees is a missing input on whatever consumed it, attributed
        to the mute via ``dropped`` below. Seeding also keeps the
        no-compatible-input error to one line per port.
        """
        key = (node_id, out_port)
        if key in resolved:
            return resolved[key]
        resolved[key] = None  # provisional

        inputs, outputs = _ports(node_id)
        output = next((p for p in outputs if p.name == out_port), None)
        if output is None:
            # An edge naming a source handle this node does not declare. Edge
            # validation will never see it either (the node and the edge are
            # both about to go), so it lands as a missing input downstream.
            return None

        match = next(
            (p for p in inputs if is_compatible(p.data_type, output.data_type)),
            None,
        )
        if match is None:
            declared = ", ".join(
                f"{p.name} ({_type_name(p.data_type)})" for p in inputs
            )
            errors.append(
                f"Bypassed node {node_id} ({active[node_id].get('type', '')}): "
                f"output '{out_port}' ({_type_name(output.data_type)}) has no "
                f"type-compatible input to forward "
                f"(inputs: {declared or 'none'})"
            )
            return None

        upstream = incoming.get((node_id, match.name))
        if upstream is None:
            return None  # nothing wired in; downstream input stays unconnected

        source, handle = upstream
        if source in active:
            upstream = _forward(source, handle)
            if upstream is None:
                return None
            source, handle = upstream

        resolved[key] = (source, handle)
        links.append(
            BypassLink(
                node_id=node_id,
                node_type=str(active[node_id].get("type", "")),
                output=out_port,
                input=match.name,
                source=source,
                source_handle=handle,
            )
        )
        return resolved[key]

    def _trigger_targets(node_id: str) -> list[str]:
        """First non-bypassed nodes downstream, in breadth-first edge order."""
        out: list[str] = []
        seen = {node_id}
        queue = deque([node_id])
        while queue:
            current = queue.popleft()
            for nxt in data_out.get(current, []):
                if nxt in seen:
                    continue
                seen.add(nxt)
                if nxt in active:
                    queue.append(nxt)
                else:
                    out.append(nxt)
        return out

    new_edges: list[dict] = []
    dropped: dict[tuple[str, str], str] = {}
    for edge in edges:
        edge_type = edge.get("type", "data")
        source, target = edge["source"], edge["target"]

        if target in active:
            # Consumed by the pass-through map — except a trigger, which is a
            # marker rather than a value and moves on to what the node fed.
            if edge_type == "trigger":
                for index, downstream in enumerate(_trigger_targets(target)):
                    moved = dict(edge)
                    moved["target"] = downstream
                    if "id" in moved:
                        moved["id"] = f"{moved['id']}:bypass:{index}"
                    new_edges.append(moved)
            continue

        if source in active:
            if edge_type == "trigger":
                continue  # a bypassed node emits nothing, triggers included
            forwarded = _forward(source, edge.get("sourceHandle", ""))
            if forwarded is None:
                # Nothing to carry across. Remember who caused it so the
                # missing input this creates can name the mute.
                dropped[(target, edge.get("targetHandle", ""))] = source
                continue
            rewired = dict(edge)
            rewired["source"], rewired["sourceHandle"] = forwarded
            new_edges.append(rewired)
            continue

        new_edges.append(edge)

    new_nodes = [n for n in nodes if n["id"] not in active]
    return BypassResolution(new_nodes, new_edges, errors, links, dropped)


def container_bypass_errors(
    nodes: list[dict],
    *,
    include_presets: bool = True,
) -> list[str]:
    """Refuse ``bypassed`` on nodes whose ports come from a definition.

    A preset or a subgraph instance expands into a sub-graph whose ports come
    from a definition rather than a node class, so the pass-through rule above
    (first type-compatible input wins) has nothing to match on.

    Every caller runs this BEFORE expansion, because expansion is what removes
    the node that has to be named: once an instance is inlined there is no
    ``bypassed`` flag left for :func:`resolve_bypass` to object to. That is how
    ``POST /api/graph/validate`` came to green-light a graph that
    :func:`prepare_executable_graph` then refused.

    ``include_presets=False`` is for :func:`validate_graph`, which does NOT
    expand preset nodes -- they survive into :func:`resolve_bypass`, which
    names them itself, and saying it twice helps nobody.
    """
    errors: list[str] = []
    if include_presets:
        bypassed_presets = sorted(
            node["id"]
            for node in nodes
            if _is_bypassed(node)
            and str(node.get("type", "")).startswith("preset:")
        )
        if bypassed_presets:
            errors.append(
                "Bypass is not supported on preset node(s): "
                + ", ".join(bypassed_presets)
            )
    bypassed_subgraphs = sorted(
        node["id"]
        for node in nodes
        if _is_bypassed(node)
        and subgraph_id_of(node.get("type", "")) is not None
    )
    if bypassed_subgraphs:
        errors.append(
            "Bypass is not supported on subgraph instance(s): "
            + ", ".join(bypassed_subgraphs)
        )
    return errors


#: The ``type`` the canvas serializes a note under. Not a registry key and
#: never will be: a note has no ports, no params and nothing to execute.
NOTE_NODE_TYPE = "note"


def is_note_node(node: dict) -> bool:
    """Is *node* a canvas note rather than something the graph runs?

    A note travels in the graph's ``nodes`` list because that is the only
    list a graph file has, and it is written exactly as
    ``{"id": ..., "type": "note", "position": ..., "data": {...}}`` -- no
    ``params`` key at all. Every reader that walks that list has to tell the
    two apart; ``POST /api/graph/export`` and ``app.core.project`` did so
    with a literal comparison each, and this is that comparison named once,
    for them, for :func:`validate_graph` below, and for the example test
    suites that read shipped graphs off disk.

    Exact, deliberately: ``noteNode`` is the react-flow component type,
    which the serializer never writes to a file, and an unknown spelling is
    a node type nobody registered -- which the unknown-type branch already
    reports.
    """
    return node.get("type") == NOTE_NODE_TYPE


def drop_notes(
    nodes: list[dict], edges: list[dict]
) -> tuple[list[dict], list[dict]]:
    """*nodes* and *edges* without the notes and the edges touching them.

    Both graph-wide entry points start here -- :func:`validate_graph` and
    :func:`prepare_executable_graph` -- and they have to agree: validate
    answering "clean" for a graph the run then refuses is worse than either
    answer on its own, because the refusal arrives mid-run, after the nodes
    upstream of the note have already done their work.

    The edges go with the notes. The canvas draws no handle on a note, so it
    cannot make such an edge, but a hand-edited or machine-written file can
    carry one and ``POST /api/graph/export`` has dropped rather than refused
    it since notes existed.
    """
    if not any(is_note_node(node) for node in nodes):
        return nodes, edges
    note_ids = {node["id"] for node in nodes if is_note_node(node)}
    return (
        [node for node in nodes if node["id"] not in note_ids],
        [
            edge for edge in edges
            if edge["source"] not in note_ids and edge["target"] not in note_ids
        ],
    )


def _is_served_device_value(param_def: Any, value: Any) -> bool:
    """True for a per-card ``cuda:N`` / ``mps:N`` on a node ``device`` param.

    A node-level ``device`` param declares the static
    ``DEVICE_PARAM_OPTIONS`` (auto, cpu, cuda, mps), while the node API
    serves the machine's list through ``device_options``, which adds the
    per-card forms. The SELECT check accepts those forms so a choice the UI
    offers is not refused at run or export time (#802). Only already
    normalised spellings match, the same ones the UI serves.
    """
    return (
        param_def.name == "device"
        and tuple(param_def.options) == DEVICE_PARAM_OPTIONS
        and isinstance(value, str)
        and DEVICE_PATTERN.match(value) is not None
    )


def validate_graph(
    nodes: list[dict],
    edges: list[dict],
    preset_fallback: dict | None = None,
    subgraphs: Any = None,
) -> list[str]:
    """Validate a graph definition. Returns list of errors (empty = valid).

    ``preset_fallback`` (ID6) lets a graph-embedded preset (one the
    server's registry does not know) validate as present -- see
    ``build_preset_fallback``.

    ``subgraphs`` (core#137) is the graph's own definition list. When it is
    given, subgraph instances are INLINED before anything else is checked, so
    validation sees the graph that would actually run: port types across the
    boundary, required inputs inside the definition, and -- the reason this
    matters most -- a cycle that only exists once the boundary is crossed.
    Treating an instance as opaque the way a preset node is treated would let
    a definition-internal loop reach the executor, where it surfaces as a
    stall rather than an error naming the nodes involved.

    Bypassed nodes (core#128) are resolved away first, so every check below
    runs against the graph that would actually execute: a node whose only
    upstream is bypassed is checked against what the bypass forwards, not
    against the node the user muted.

    Notes are removed before any of that, for the same reason and one step
    earlier: they are annotations the canvas keeps in the node list, not
    something the graph runs -- see :func:`is_note_node`.
    """
    errors: list[str] = []
    # Dropped first, so no check below has to know what a note is -- see
    # :func:`drop_notes`, which the execution preflight calls in the same
    # place for the same reason.
    nodes, edges = drop_notes(nodes, edges)
    # Before expansion, because expansion is what removes the instance node
    # AND its ``bypassed`` flag -- see :func:`container_bypass_errors`. Preset
    # nodes are excluded: they are still here when `resolve_bypass` runs
    # below, and it names them itself.
    errors.extend(container_bypass_errors(nodes, include_presets=False))
    # Checked here, not only inside expansion: expansion is skipped entirely
    # for a graph with no instances, and validate must not answer "clean" for
    # a graph the run refuses.
    duplicate_errors = duplicate_node_id_errors(nodes)
    errors.extend(duplicate_errors)
    # A preset cannot carry a graph-local subgraph reference. Reported before
    # expansion, while the preset node is still standing to be named.
    errors.extend(preset_subgraph_errors(nodes, preset_fallback))
    if any(subgraph_id_of(n.get("type", "")) is not None for n in nodes):
        try:
            nodes, edges, _ = expand_subgraphs_deep(
                nodes, edges, build_subgraph_index(subgraphs)
            )
        except GraphValidationError as exc:
            # Report and keep going against the UNEXPANDED graph: the file's
            # standing rule is to show every problem at once, and an instance
            # whose definition is missing still has checkable neighbours.
            #
            # Skipped when the sentence is already in `errors`: expansion
            # re-raises the duplicate-id refusal, and one fault has to produce
            # one line.
            #
            # Two comparisons, not one. Expansion raises the duplicate lines
            # JOINED with "; " -- one string for the whole set -- while this
            # function reports them one per entry. With a single duplicate the
            # join equals that one entry and `not in errors` is enough; with
            # two or more it equals nothing in the list and the concatenation
            # is appended as a spurious extra line. Comparing against the join
            # of the list this function actually produced covers both, and
            # only that: a duplicate set expansion finds but this function did
            # not (ids that come into existence during expansion) still gets
            # reported.
            #
            # args[0], not str(exc): a refusal such as subgraph_triggered_empty
            # is a ValidationIssue, and str() would drop its code and node.
            message = exc.args[0] if exc.args and isinstance(exc.args[0], str) else str(exc)
            if message not in errors and message != "; ".join(duplicate_errors):
                errors.append(message)

    # Several wires into one input (#658). After block expansion, which is
    # where several outside wires into a block input meet one inner port,
    # and before bypass, which would keep one of them without a word.
    errors.extend(multiple_source_errors(nodes, edges))

    # The edges on each preset card, in the words expansion refuses them with
    # (#561). Before bypass, because a run expands presets before it
    # resolves bypass, so this reads the edges expansion reads.
    errors.extend(preset_card_errors(nodes, edges, preset_fallback))

    resolution = resolve_bypass(nodes, edges)
    errors.extend(resolution.errors)
    nodes, edges = resolution.nodes, resolution.edges
    node_map = {n["id"]: n for n in nodes}
    # After bypass, which moves a trigger off a muted node, so this reads the
    # trigger edges a run reads (#561).
    errors.extend(dangling_trigger_errors(nodes, edges))

    # --- Node-level validation (standalone, before edge checks) ---
    from .preset_registry import preset_registry
    from .validation_issues import validation_issue

    # 1. Node type existence check
    valid_node_ids: set[str] = set()
    # Nodes whose ports are NOT declared by a node class: preset nodes, and
    # subgraph instances that expansion refused. Port-level checks skip them.
    opaque_node_ids: set[str] = set()
    for node in nodes:
        node_type: str = node.get("type", "")
        # A subgraph instance only survives to here when expansion refused it
        # (unknown id, recursion, bad boundary port). That refusal is already
        # in `errors` by name; treat the instance as opaque so the user does
        # not also get "Unknown node type: subgraph:<id>" for the same fault.
        if subgraph_id_of(node_type) is not None:
            opaque_node_ids.add(node["id"])
            valid_node_ids.add(node["id"])
            continue
        # Preset nodes are expanded at execution time; validate they exist in preset registry
        if node_type.startswith("preset:"):
            preset_name = node_type[len("preset:"):]
            # Before the existence check, so an installed preset of the same
            # name cannot make it pass: the run would refuse this node at
            # expansion, and validate must agree (#541). Opaque like a refused
            # subgraph instance, so the one fault is one line.
            unreadable = unreadable_preset_reached(preset_name, preset_fallback)
            if unreadable is not None:
                errors.append(unreadable.refusal(node["id"]))
                opaque_node_ids.add(node["id"])
                valid_node_ids.add(node["id"])
            elif not (preset_registry.get(preset_name) or (preset_fallback or {}).get(preset_name)):
                errors.append(validation_issue(
                    "unknown_preset",
                    f"Unknown preset: {preset_name} (node {node['id']})",
                    node_id=node["id"], preset=preset_name,
                ))
            else:
                opaque_node_ids.add(node["id"])
                valid_node_ids.add(node["id"])
            continue
        node_cls = registry.get(node_type)
        if node_cls is None:
            from .mods import unloaded_reason

            why = unloaded_reason(node_type)
            errors.append(validation_issue(
                "unknown_node_type",
                f"Unknown node type: {node_type} (node {node['id']})"
                + (f" -- {why}" if why else ""),
                node_id=node["id"], type=node_type,
                **({"reason": "mods_not_loaded"} if why else {}),
            ))
        else:
            valid_node_ids.add(node["id"])

    # A Map names a preset by its subgraph setting and looks the name up
    # among the installed presets when it runs, never in the graph's own
    # presets[]. One they do not have is refused here, in the words a card
    # naming a missing preset gets, not by the Map once a run reaches it --
    # and so is one named inside a preset that a Map runs.
    for named in preset_registry.named_presets(nodes):
        if named.definition is None:
            errors.append(named.refusal())

    # What the run is sure to refuse, found from a node's params alone
    # (round 6 H3: a PythonScript importing a module the Tier-0 gate blocks
    # validated, then failed at run time). Each node class runs its own
    # run-time check here -- ``BaseNode.static_issues``.
    for node in nodes:
        if node["id"] not in valid_node_ids or node["id"] in opaque_node_ids:
            continue
        node_cls = registry.get(node["type"])
        node_params = node.get("data", {}).get("params", {}) if isinstance(node.get("data"), dict) else {}
        try:
            issues = node_cls.static_issues(node_params if isinstance(node_params, dict) else {})
        except Exception:  # noqa: BLE001 -- a check that breaks must not break validate
            logger.exception("static_issues failed for %s", node["type"])
            issues = []
        for issue in issues:
            extra = {k: v for k, v in issue.items() if k not in ("code", "message")}
            errors.append(validation_issue(
                issue.get("code", "static_issue"),
                f"{node['type']} node {node['id']}: {issue.get('message', '')}",
                node_id=node["id"], type=node["type"], **extra,
            ))

    # 2. Required input connection check (skip opaque nodes — dynamic ports)
    connected_inputs = {
        (edge["target"], edge.get("targetHandle", ""))
        for edge in edges
    }
    for node in nodes:
        if node["id"] not in valid_node_ids or node["id"] in opaque_node_ids:
            continue
        node_cls = registry.get(node["type"])
        node_params = node.get("data", {}).get("params", {}) if isinstance(node.get("data"), dict) else {}
        for inp in node_cls.define_inputs_dynamic(node_params):
            if not inp.optional and (node["id"], inp.name) not in connected_inputs:
                # A port left unconnected BY A BYPASS reads as the user's own
                # wiring mistake unless the message says otherwise (core#128).
                #
                # The plain case (no bypass cause) gets a short "what to do"
                # too (core#201 part 3): with the sibling-root/data-ancestor
                # rescue in prepare_executable_graph, this message can no
                # longer mean "the edge exists but its source was pruned for
                # lack of a trigger" -- that shape is retained and runs
                # before validation ever sees it. What is left, here or in
                # the editor's own live check, is always a port with no
                # edge at all, so "connect an output" is the complete fix,
                # not a guess among several.
                cause = resolution.dropped.get((node["id"], inp.name))
                errors.append(validation_issue(
                    "missing_input",
                    (
                        f"Missing required input '{inp.name}' on node {node['id']} ({node['type']})"
                        + (
                            f" (input dropped because '{cause}' is bypassed)"
                            if cause
                            else " -- connect an output to this port"
                        )
                    ),
                    node_id=node["id"], port=inp.name, type=node["type"],
                    **({"cause": cause} if cause else {}),
                ))

    # 3. Parameter range validation (skip opaque nodes)
    for node in nodes:
        if node["id"] not in valid_node_ids or node["id"] in opaque_node_ids:
            continue
        node_cls = registry.get(node["type"])
        param_values = node.get("data", {}).get("params", {})
        for param_def in node_cls.define_params():
            if param_def.name not in param_values:
                continue
            value = param_values[param_def.name]
            if param_def.param_type is ParamType.SELECT:
                # A misspelt option used to pass here and either fail at run
                # time or be read as some other option (#698). A SELECT with
                # no options lists its choices elsewhere, so it is skipped.
                if (param_def.options and value not in param_def.options
                        and not _is_served_device_value(param_def, value)):
                    allowed = ", ".join(param_def.options)
                    errors.append(validation_issue(
                        "param_not_an_option",
                        (
                            f"Parameter '{param_def.name}' on node {node['id']} ({node['type']}): "
                            f"value {value!r} is not one of its options ({allowed})"
                        ),
                        node_id=node["id"], param=param_def.name, value=value,
                        options=allowed,
                    ))
                continue
            # Both comparisons under one guard, because a bound is only
            # meaningful against a value that can be ORDERED against it and
            # the check used to assume that silently (#193). ``"abc" < 1``
            # and ``None < 1`` both raise TypeError, and the raise escaped
            # ``validate_graph`` entirely: the run route is written to turn
            # this function's return value into a 409 ``invalid_graph``
            # envelope, so a value it could not compare arrived at the
            # client as a 500 with no idea which parameter caused it.
            #
            # Not hypothetical in either direction. A hand-authored
            # graph.json or a direct API POST can put a string on an INT
            # param; and the canvas's own numeric field yields NaN for a
            # CLEARED input, which ``JSON.stringify`` writes as ``null`` --
            # so a saved graph with an emptied box was a 500 waiting to be
            # re-run. A non-comparable value is a validation error, and is
            # now reported as one, naming the parameter like its
            # neighbours.
            #
            # ``except TypeError`` rather than an isinstance check on
            # (int, float): the predicate that matters is "does it order
            # against the bound", which numpy scalars and a plugin's own
            # numeric type satisfy without being either.
            try:
                below = (param_def.min_value is not None
                         and value < param_def.min_value)
                above = (param_def.max_value is not None
                         and value > param_def.max_value)
            except TypeError:
                errors.append(validation_issue(
                    "param_not_number",
                    (
                        f"Parameter '{param_def.name}' on node {node['id']} ({node['type']}): "
                        f"value {value!r} is not a number, so it cannot be "
                        f"checked against its allowed range"
                    ),
                    node_id=node["id"], param=param_def.name, value=value,
                ))
                continue
            if below:
                errors.append(validation_issue(
                    "param_below_min",
                    (
                        f"Parameter '{param_def.name}' on node {node['id']} ({node['type']}): "
                        f"value {value} is below minimum {param_def.min_value}"
                    ),
                    node_id=node["id"], param=param_def.name, value=value,
                    min=param_def.min_value,
                ))
            if above:
                errors.append(validation_issue(
                    "param_above_max",
                    (
                        f"Parameter '{param_def.name}' on node {node['id']} ({node['type']}): "
                        f"value {value} is above maximum {param_def.max_value}"
                    ),
                    node_id=node["id"], param=param_def.name, value=value,
                    max=param_def.max_value,
                ))

    # 4. Switch rules its ports cannot express (#655): which input a param
    # selector names, and one type across the inputs it chooses between.
    from ..nodes.dataflow.switch_node import switch_graph_errors, switch_output_types

    switch_nodes = [n for n in nodes if n["id"] in valid_node_ids]
    errors.extend(switch_graph_errors(switch_nodes, edges, registry, opaque_node_ids))
    switch_types = switch_output_types(switch_nodes, edges, registry, opaque_node_ids)

    # --- Edge-level validation ---

    for edge in edges:
        # Trigger edges are control-flow markers, not data connections.
        if edge.get("type", "data") == "trigger":
            continue

        src = node_map.get(edge["source"])
        tgt = node_map.get(edge["target"])
        if not src or not tgt:
            errors.append(f"Edge references missing node: {edge}")
            continue

        # Skip edge validation when either end is opaque (ports are dynamic)
        if src["id"] in opaque_node_ids or tgt["id"] in opaque_node_ids:
            continue

        src_cls = registry.get(src["type"])
        tgt_cls = registry.get(tgt["type"])
        if not src_cls or not tgt_cls:
            # The node-level check above already named that node, unknown type
            # or unknown preset, in a coded line. A second, uncoded line here
            # for each of its edges reached the editor as an extra English toast.
            continue

        src_port = edge.get("sourceHandle", "")
        tgt_port = edge.get("targetHandle", "")
        # define_{outputs,inputs}_dynamic let param-driven nodes (SplitNode's
        # `chunks`, PythonScriptNode's `input_ports`/`output_ports`) expose
        # their live port set. Nodes that don't override fall back to the
        # static definitions via BaseNode's defaults.
        src_params = src.get("data", {}).get("params", {}) if isinstance(src.get("data"), dict) else {}
        tgt_params = tgt.get("data", {}).get("params", {}) if isinstance(tgt.get("data"), dict) else {}
        src_outputs = {p.name: p for p in src_cls.define_outputs_dynamic(src_params)}
        tgt_inputs = {p.name: p for p in tgt_cls.define_inputs_dynamic(tgt_params)}

        if src_port not in src_outputs:
            # These sentences name node TYPES only; the node ids ride along
            # beside them, so a client can tell which of two Linears is meant.
            errors.append(validation_issue(
                "invalid_output_port",
                f"Invalid output port '{src_port}' on {src['type']}",
                node_id=src["id"], port=src_port, type=src["type"],
                target=tgt["id"],
            ))
            continue
        if tgt_port not in tgt_inputs:
            errors.append(validation_issue(
                "invalid_input_port",
                f"Invalid input port '{tgt_port}' on {tgt['type']}",
                node_id=tgt["id"], port=tgt_port, type=tgt["type"],
                source=src["id"],
            ))
            continue

        # A Switch output carries the type of the inputs it chooses between.
        src_type = switch_types.get(src["id"], src_outputs[src_port].data_type)
        if not is_compatible(src_type, tgt_inputs[tgt_port].data_type):
            errors.append(validation_issue(
                "type_mismatch",
                (
                    f"Type mismatch: {src['type']}.{src_port} ({src_type}) "
                    f"-> {tgt['type']}.{tgt_port} ({tgt_inputs[tgt_port].data_type})"
                ),
                node_id=tgt["id"], source=src["id"], source_port=src_port,
                source_type=_type_name(src_type),
                port=tgt_port,
                target_type=_type_name(tgt_inputs[tgt_port].data_type),
            ))

    # NEW: Entry-point rules
    entry_ids = find_entry_points(nodes, edges)
    if not entry_ids:
        errors.append(validation_issue(
            "no_entry_points",
            (
                "Graph has no entry points. Add a Start node and connect "
                "it to the node you want to start execution from."
            ),
        ))
        # Still run remaining checks so user sees all problems at once
        executable_node_ids = {n["id"] for n in nodes}
    else:
        executable_node_ids = reachable_from_entry_points(entry_ids, edges)

    # MODIFIED: Run cycle detection on the EXECUTABLE subgraph only.
    # Drafts (nodes outside executable_node_ids) are skipped.
    executable_nodes = [n for n in nodes if n["id"] in executable_node_ids]
    executable_edges = [
        e for e in edges
        if e["source"] in executable_node_ids
        and e["target"] in executable_node_ids
        and e.get("type", "data") == "data"
    ]
    cycle = find_cycle(executable_nodes, executable_edges)
    if cycle is not None:
        errors.append(validation_issue(
            "cycle", describe_cycle(cycle), node_id=cycle[0], path=list(cycle),
        ))

    return errors


def find_cycle(nodes: list[dict], edges: list[dict]) -> list[str] | None:
    """Return one cycle as a closed path of node ids, or ``None``.

    ``["a", "b", "a"]`` reads left to right as the edges that close the loop.
    Trigger edges are markers, not dependencies, so they are excluded exactly
    as they are from :func:`topological_sort`; an edge whose endpoint is not
    in *nodes* is skipped, because edge validation already reports it and a
    KeyError here would replace a clean 4xx with a 500.
    """
    known = {n["id"] for n in nodes}
    adj: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        if edge.get("type", "data") == "trigger":
            continue
        if edge["source"] not in known or edge["target"] not in known:
            continue
        adj[edge["source"]].append(edge["target"])

    WHITE, GREY, BLACK = 0, 1, 2
    color: dict[str, int] = {nid: WHITE for nid in known}
    path: list[str] = []

    # Iterative DFS: a deeply chained graph must not blow the Python stack on
    # what is only a validation pass.
    for root in (n["id"] for n in nodes):
        if color[root] != WHITE:
            continue
        stack: list[tuple[str, int]] = [(root, 0)]
        color[root] = GREY
        path.append(root)
        while stack:
            node, index = stack[-1]
            neighbors = adj[node]
            if index >= len(neighbors):
                stack.pop()
                color[node] = BLACK
                path.pop()
                continue
            stack[-1] = (node, index + 1)
            nxt = neighbors[index]
            if color[nxt] == GREY:
                return path[path.index(nxt):] + [nxt]
            if color[nxt] == WHITE:
                color[nxt] = GREY
                path.append(nxt)
                stack.append((nxt, 0))
    return None


def describe_cycle(cycle: list[str]) -> str:
    """One error line for a cycle, naming both sides of any boundary crossed.

    Flattened subgraph ids read ``<instance>/<inner>``, so the path itself
    already names the instance node AND the node inside it. The trailing
    clause states which instances are involved, because the loop the user has
    to break may be entirely inside a definition -- invisible on the canvas,
    where the instance is one opaque box.

    EVERY enclosing instance is named, not just the outermost one: an id like
    ``blk/nest/p`` sits inside ``blk`` (which the canvas shows) and inside
    ``blk/nest`` (which only the definition of ``blk`` shows), and the user
    has to open both to reach the edge that closes the loop. Order is
    outermost-first so the clause reads as a path inward.

    This is the one place that reads structure out of the id STRING rather
    than out of the container map, because a cycle is reported from a bare
    list of ids. It is sound for expanded ids -- :func:`expand_subgraphs`
    refuses a flattening that is ambiguous -- but a hand-written top-level id
    containing a slash will still be described as if it were namespaced.
    """
    rendered = " -> ".join(cycle)
    instances: list[str] = []
    for node_id in cycle:
        parts = node_id.split(SUBGRAPH_SEPARATOR)
        for depth in range(1, len(parts)):
            instance = SUBGRAPH_SEPARATOR.join(parts[:depth])
            # A leading separator yields an empty prefix, which names nothing.
            if instance and instance not in instances:
                instances.append(instance)
    if not instances:
        return f"Graph contains a cycle: {rendered}"
    return (
        f"Graph contains a cycle: {rendered} (crosses subgraph instance(s): "
        + ", ".join(instances)
        + ")"
    )


def _has_cycle(nodes: list[dict], edges: list[dict]) -> bool:
    return find_cycle(nodes, edges) is not None


def find_entry_points(
    nodes: list[dict],
    edges: list[dict],
) -> list[str]:
    """Return ids of nodes that are entry points.

    A node is an entry point if it has at least one incoming trigger edge
    (i.e. it is connected from a Start node). Start nodes themselves are
    NOT entry points — they are markers that designate entry points via
    their trigger edges.

    The order of returned ids matches the order in `nodes` for determinism.
    """
    nodes_with_trigger_in: set[str] = {
        e["target"]
        for e in edges
        if e.get("type", "data") == "trigger"
    }
    return [n["id"] for n in nodes if n["id"] in nodes_with_trigger_in]


def reachable_from_entry_points(
    entry_ids: list[str],
    edges: list[dict],
) -> set[str]:
    """BFS forward from entry_ids through DATA edges only.

    Trigger edges are markers, not data dependencies, and are not
    traversed. The seed entry_ids themselves are always included in the
    result, regardless of edge types.
    """
    reachable: set[str] = set(entry_ids)
    frontier: list[str] = list(entry_ids)
    # Build adjacency list of data edges only.
    adj: dict[str, list[str]] = {}
    for e in edges:
        if e.get("type", "data") == "data":
            adj.setdefault(e["source"], []).append(e["target"])
    while frontier:
        node = frontier.pop()
        for next_node in adj.get(node, []):
            if next_node not in reachable:
                reachable.add(next_node)
                frontier.append(next_node)
    return reachable


def topological_sort(nodes: list[dict], edges: list[dict]) -> list[str]:
    """Kahn's algorithm. Returns ordered node IDs.

    Trigger edges (type="trigger") are excluded from in-degree calculation
    because they are execution markers, not data dependencies.
    """
    in_degree: dict[str, int] = {n["id"]: 0 for n in nodes}
    adj: dict[str, list[str]] = defaultdict(list)

    for edge in edges:
        if edge.get("type", "data") == "trigger":
            continue  # markers, not dependencies
        adj[edge["source"]].append(edge["target"])
        if edge["target"] in in_degree:
            in_degree[edge["target"]] += 1

    queue = deque(nid for nid, deg in in_degree.items() if deg == 0)
    order: list[str] = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for neighbor in adj[node]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    if len(order) != len(nodes):
        raise GraphValidationError("Graph contains a cycle")

    return order


def topological_levels(nodes: list[dict], edges: list[dict]) -> list[list[str]]:
    """Kahn's algorithm returning nodes grouped by DAG level for parallel execution.

    Trigger edges (type="trigger") are excluded from in-degree calculation
    because they are execution markers, not data dependencies. A node that
    only receives a trigger edge is still considered a root (level 0).
    """
    in_degree: dict[str, int] = {n["id"]: 0 for n in nodes}
    adj: dict[str, list[str]] = defaultdict(list)

    for edge in edges:
        if edge.get("type", "data") == "trigger":
            continue  # markers, not dependencies
        adj[edge["source"]].append(edge["target"])
        if edge["target"] in in_degree:
            in_degree[edge["target"]] += 1

    queue = deque(nid for nid, deg in in_degree.items() if deg == 0)
    levels: list[list[str]] = []

    while queue:
        level = list(queue)
        levels.append(level)
        next_queue: deque[str] = deque()
        for node in level:
            for neighbor in adj[node]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    next_queue.append(neighbor)
        queue = next_queue

    total = sum(len(lv) for lv in levels)
    if total != len(nodes):
        raise GraphValidationError("Graph contains a cycle")

    return levels


def _is_live_handle(value: Any) -> bool:
    """True for an ``nn.Module`` or a ``torch.optim.Optimizer``.

    These are the objects a node changes in place (``train()``/``eval()``,
    ``to(device)``, an optimizer step), and every consumer of the output
    they came from holds the same one.
    """
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency
        return False
    return isinstance(value, (torch.nn.Module, torch.optim.Optimizer))


def shared_handle_groups(
    level: list[str],
    inputs_of: Callable[[str], Iterable[Any]],
) -> list[list[str]]:
    """Split *level* into groups that may run concurrently (#696).

    Nodes that receive the SAME live model or optimizer object end up in one
    group, transitively, and keep their order from *level*; a group runs one
    node at a time. Every other node is a group of its own, so independent
    branches keep their parallelism. *inputs_of* yields the input values a
    node is about to receive.

    Running two of them at once is a data race on one module: Inference's
    ``eval()`` switches Dropout and BatchNorm off in the middle of a
    TrainingLoop's epoch, its ``to(device)`` moves the weights out from under
    it, and two TrainingLoops stepping one module fail autograd's version
    check.
    """
    parent = {nid: nid for nid in level}

    def find(nid: str) -> str:
        while parent[nid] != nid:
            parent[nid] = parent[parent[nid]]
            nid = parent[nid]
        return nid

    owner: dict[int, str] = {}
    for nid in level:
        for value in inputs_of(nid):
            if not _is_live_handle(value):
                continue
            first = owner.setdefault(id(value), nid)
            root_a, root_b = find(first), find(nid)
            if root_a != root_b:
                # The earlier node in the level stays the root, so a group
                # is keyed by its first member.
                if level.index(root_a) <= level.index(root_b):
                    parent[root_b] = root_a
                else:
                    parent[root_a] = root_b

    groups: dict[str, list[str]] = {}
    for nid in level:
        groups.setdefault(find(nid), []).append(nid)
    return list(groups.values())


#: Node types that update the weights of the model wired into them. One model
#: output feeding two of these trains a single module twice (#696).
_MODEL_TRAINING_NODE_TYPES = frozenset(
    {"TrainingLoop", "DiffusionTrainingLoop", "Optimizer"})


def shared_model_training_warnings(
    nodes: list[dict], edges: list[dict],
) -> list[str]:
    """One warning per model output wired into more than one trainer.

    A comparison built as two Optimizer -> TrainingLoop arms off one
    SequentialModel trains ONE module: the arms share weights, and on a run
    where they take turns the second arm starts from the first one's
    result. The graph is legal and runs, so this is a warning and never a
    refusal. Counted per kind (loops, optimizers), so the ordinary single
    arm, where the model feeds one Optimizer and one TrainingLoop, is quiet.
    """
    from .validation_issues import validation_issue

    node_type = {n["id"]: n.get("type", "") for n in nodes}
    consumers: dict[tuple[str, str], dict[str, set[str]]] = {}
    for edge in edges:
        if edge.get("type", "data") == "trigger":
            continue
        kind = node_type.get(edge.get("target", ""), "")
        if kind not in _MODEL_TRAINING_NODE_TYPES:
            continue
        if edge.get("targetHandle", "") != "model":
            continue
        group = "optimizer" if kind == "Optimizer" else "loop"
        source = (edge["source"], edge.get("sourceHandle", ""))
        consumers.setdefault(source, {}).setdefault(group, set()).add(
            edge["target"])

    warnings: list[str] = []
    for (source_id, source_port), by_kind in consumers.items():
        # The loops name the arms best; the optimizers when only they fan out.
        trainers = sorted(by_kind.get("loop", ()))
        if len(trainers) < 2:
            trainers = sorted(by_kind.get("optimizer", ()))
        if len(trainers) < 2:
            continue
        warnings.append(validation_issue(
            "shared_model_training",
            f"Node '{source_id}' output '{source_port}' is trained by "
            f"{len(trainers)} nodes ({', '.join(trainers)}). They share one "
            "set of weights, and each one continues from what the others "
            "left. To compare training setups fairly, give each arm its "
            "own model node.",
            node_id=source_id,
            port=source_port,
            trainers=trainers,
        ))
    return warnings


def _lazy_seed_backends_absent(torch: Any) -> bool:
    """True when no backend that torch seeds LAZILY can ever initialise.

    ``torch.manual_seed`` hands CUDA, XPU and MTIA a callback queued until
    that backend initialises, and each queueing records
    ``traceback.format_stack()``. From inside the engine's call stack that is
    roughly 0.2 ms per backend -- 0.6 ms per seeded node, more than a tiny
    tensor op costs. A backend that is not available never initialises, so
    its queued callback never runs and skipping the queueing changes no
    generator anywhere. A registered custom (privateuse1) backend keeps the
    full path, since its seeding hook is out of our hands.
    """
    try:
        return not (
            torch.cuda.is_available()
            or torch.xpu.is_available()
            or torch.mtia.is_available()
            or hasattr(torch, torch._C._get_privateuse1_backend_name())
        )
    except Exception:  # pragma: no cover - an odd torch build: be safe
        return False


def _fast_torch_seed(torch: Any, value: int) -> None:
    """The MPS and CPU half of ``torch.manual_seed``, through private names.

    Its own function so a test can make exactly this part fail, the way a
    torch release that moved one of these names would, while the public
    ``torch.manual_seed`` the fallback uses keeps working.
    """
    if not torch.mps._is_in_bad_fork():
        torch.mps.manual_seed(value)
    torch.default_generator.manual_seed(value)


def _seed_node_rngs(seed: int) -> None:
    """``seeding.seed_rngs`` for the per-node seed, without the dead queueing.

    Leaves ``random``, ``numpy``, the torch CPU generator and the MPS
    generator in exactly the state ``seed_rngs`` would (pinned by
    ``test_engine_overhead_equivalence``); falls back to ``seed_rngs``
    itself whenever a lazily seeded backend is present.
    """
    import torch

    if not _lazy_seed_backends_absent(torch):
        seed_rngs(seed)
        return
    value = int(seed) % SEED_SPACE
    import random

    random.seed(value)
    try:
        import numpy as np

        np.random.seed(value)
    except Exception:  # pragma: no cover - numpy always present in practice
        logger.debug("numpy seeding skipped", exc_info=True)
    try:
        _fast_torch_seed(torch, value)
    except Exception:
        # These mirror torch.manual_seed through names torch does not
        # promise to keep. If a torch release moves one, seed the supported
        # way: it sets every generator again, so a half-done fast path
        # leaves nothing behind.
        logger.debug("fast per-node seeding unavailable", exc_info=True)
        seed_rngs(seed)


def invoke_node(
    instance: BaseNode,
    inputs: dict[str, Any],
    params: dict[str, Any],
    *,
    progress_callback: Callable[[dict], None] | None = None,
    context: "ExecutionContext | None" = None,
) -> dict[str, Any]:
    """Call ``instance.execute`` with exactly the keywords it declares, on
    inputs already aligned to the device this node runs on.

    Node authors opt in to ``progress_callback`` / ``context`` by naming them
    in their ``execute`` signature; undeclared ones are dropped here. Both the
    graph engine and exported Python runners route every node call through
    this helper, so invocation semantics can never drift between the canvas
    and an exported script.

    **Device alignment.** ``ExecutionContext.device`` describes one device for
    the whole run, and ``StatefulModuleMixin`` already puts every layer node's
    module there. The other half of that sentence -- getting the *tensors*
    there -- used to be each node's own job, and the record shows what that
    costs: a graph died with "Expected all tensors to be on the same device"
    until #347 taught ``PolicyRollout`` to bridge, and the identical failure
    came back through ``Conv2d`` from a source node that had never learned the
    same lesson. Fourteen nodes create tensors from nothing; four of them
    remembered.

    Aligning here makes it structural instead of remembered. Every node gets
    its inputs on its own device, including third-party plugin nodes and a
    teacher's custom node, neither of which any amount of reviewing the
    builtin set can reach. A tensor already in the right place is returned
    unchanged by ``.to()``, so the aligned case -- which is all of CPU-only
    running, and all of a correctly-behaved graph -- costs nothing.

    Only tensors move; see :func:`align_tensors` for why a module handed
    across a wire deliberately does not. A node whose work is genuinely
    host-side -- one that hands its input straight to numpy, sklearn or
    matplotlib -- says ``align_inputs = False`` and is left alone; see
    :attr:`BaseNode.align_inputs`.

    **Missing params.** A param the graph leaves out reaches ``execute`` at
    its declared default (:func:`~app.core.param_defaults.fill_missing_params`),
    never at whatever ``params.get(name, fallback)`` the node happens to
    spell. Filled here as well as in :func:`prepare_executable_graph` because
    an exported script and the Map node's inner calls reach a node only
    through this helper.
    """
    params = fill_missing_params(type(instance), params)
    if (
        context is not None
        and getattr(context, "device", None)
        and inputs
        and getattr(instance, "align_inputs", True)
    ):
        from .device_utils import align_tensors, node_target_device

        inputs = align_tensors(
            inputs, node_target_device(params, context, instance))

    sig = inspect.signature(instance.execute)
    call_kwargs: dict[str, Any] = {}
    if "progress_callback" in sig.parameters:
        call_kwargs["progress_callback"] = progress_callback
    if "context" in sig.parameters:
        call_kwargs["context"] = context
    return instance.execute(inputs, params, **call_kwargs)


def prepare_executable_graph(
    nodes: list[dict],
    edges: list[dict],
    *,
    preset_fallback: dict | None = None,
    subgraphs: Any = None,
    output_aliases: dict[tuple[str, str], tuple[str, str]] | None = None,
    fill_defaults: bool = False,
    bypassed_ids: list[str] | None = None,
    unselected_ids: list[str] | None = None,
) -> tuple[list[dict], list[dict], dict[str, str]]:
    """Expand subgraphs and presets, resolve bypass, prune drafts, validate.

    This is the structural preflight used immediately before execution. It is
    also safe for callers such as Python export that need the exact same preset
    grouping and draft-pruning semantics without actually running any nodes.

    The returned map is ``internal node id -> IMMEDIATELY ENCLOSING container
    node id`` and covers both preset internals and subgraph internals.
    Downstream readers -- reachability retention below, the status roll-up in
    :func:`execute_graph`, the exporter's grouping -- all read that one map,
    but none of them can read it with a single lookup: nesting makes it a
    CHAIN (``blk/nest/mul -> blk/nest -> blk``) whose intermediate links name
    ids that no longer exist in the returned node list. Every reader walks it
    with :func:`outermost_container` -- the retention below, the roll-up, and
    the exporter.

    ``output_aliases``, when given, receives ``(node, output port) -> (node,
    port)`` for every output port that is drawn but never produced by a node
    of its own: a container's exposed outputs, and what a bypassed node
    forwards. It is a chain too, for the same reason, and
    :func:`aliases_by_target` walks it.

    ``fill_defaults=True`` -- what :func:`execute_graph` passes -- gives every
    node each param it leaves out at its declared default
    (:func:`~app.core.param_defaults.fill_missing_params`), on a copy, so the
    run's cache keys and the validation here read the params the node gets.
    The exporter leaves it off: its script lists exactly the params the graph
    carries, and ``invoke_node`` fills in the rest when the script runs.

    ``bypassed_ids``, when given, receives the id of every node bypass
    resolution removed, flattened as the run names it (``blk/n`` for a node
    inside a block). None of them will ever run, so a run reports them as
    ``bypassed`` up front rather than leaving them to look queued (#559).

    ``unselected_ids``, when given, receives the id of every node left out
    because its values reach only inputs a Switch's selector param does not
    pick (#656, :func:`~app.nodes.dataflow.switch_node.unselected_node_ids`).
    They are validated with the rest of the graph first, so a broken wire in
    an unselected branch is still reported; then they are removed, so neither
    the run nor the exported script executes them. A run reports them as
    ``unselected`` up front, as it reports bypassed nodes.
    """

    # Dropped first, exactly where :func:`validate_graph` drops them: an edge
    # into a note makes the note reachable, and a reachable note reaches the
    # registry lookup in `_execute_single_node` -- mid-run, after its upstream
    # has already executed. The validator tolerates such a file, so the run
    # has to as well.
    nodes, edges = drop_notes(nodes, edges)

    # Refused before expansion, while the container node still exists to be
    # named -- see :func:`container_bypass_errors`.
    container_bypass = container_bypass_errors(nodes)
    if container_bypass:
        raise GraphValidationError("; ".join(container_bypass))

    # A preset that names a subgraph is refused here, before either expansion
    # runs. The order below is one-way -- subgraphs, then presets, never back
    # -- so a `subgraph:` node arriving out of a preset would reach the
    # executor unexpanded. `validate_graph` reports the same thing, from the
    # same function, so the two surfaces cannot drift.
    preset_subgraphs = preset_subgraph_errors(nodes, preset_fallback)
    if preset_subgraphs:
        raise GraphValidationError("; ".join(preset_subgraphs))

    internal_to_preset: dict[str, str] = {}
    # Subgraphs first: a definition may contain preset nodes, so expanding it
    # feeds the preset loop below. The reverse is REFUSED rather than
    # supported (see `preset_subgraph_errors` just above) -- a preset's
    # internals can name a graph-local subgraph id, because
    # `build_preset_fallback` reads the graph's own client-supplied
    # `presets[]` and `/api/presets/create` used to copy node types verbatim.
    nodes, edges, subgraph_map = expand_subgraphs_deep(
        nodes, edges, build_subgraph_index(subgraphs),
        output_aliases=output_aliases,
    )
    internal_to_preset.update(subgraph_map)

    expanded_nodes, expanded_edges = nodes, edges
    for _ in range(10):
        if not any(
            node.get("type", "").startswith("preset:")
            for node in expanded_nodes
        ):
            break
        expanded_nodes, expanded_edges, mapping = expand_presets(
            expanded_nodes,
            expanded_edges,
            preset_fallback=preset_fallback,
            output_aliases=output_aliases,
        )
        internal_to_preset.update(mapping)

    if any(
        node.get("type", "").startswith("preset:")
        for node in expanded_nodes
    ):
        raise GraphValidationError("Preset nesting exceeds the maximum depth of 10")

    # One source per input (#658), on the fully expanded graph -- a preset's
    # own edges included -- and before bypass, as validate_graph checks it.
    several = multiple_source_errors(expanded_nodes, expanded_edges)
    if several:
        raise GraphValidationError("; ".join(several))

    # Bypass BEFORE reachability: a bypassed node is not part of the graph, so
    # what is reachable, what the topological order is, and what the exporter
    # emits are all decided on the graph the user actually asked to run.
    bypass = resolve_bypass(expanded_nodes, expanded_edges)
    if bypass.errors:
        raise GraphValidationError("; ".join(bypass.errors))
    if bypassed_ids is not None and bypass.nodes is not expanded_nodes:
        kept = {node["id"] for node in bypass.nodes}
        bypassed_ids.extend(
            node["id"] for node in expanded_nodes if node["id"] not in kept
        )
    expanded_nodes, expanded_edges = bypass.nodes, bypass.edges
    # A trigger edge naming a node the graph does not have (#561). Checked on
    # the whole graph: an edge to a missing node is pruned below, so the
    # closing validate_graph never sees it.
    dangling = dangling_trigger_errors(expanded_nodes, expanded_edges)
    if dangling:
        raise GraphValidationError("; ".join(dangling))
    if output_aliases is not None:
        # A bypassed node never runs: each output it forwards IS the value
        # its consumers received, so that is what reading the port reads.
        for link in bypass.links:
            output_aliases[(link.node_id, link.output)] = (
                link.source, link.source_handle,
            )

    if fill_defaults:
        # A param a node leaves out runs as its declared default, so the cache
        # key and the validation below read what the node will get:
        # fill_missing_params, on a COPY -- a top-level node here is still the
        # caller's own dict. A type the registry does not know stays as it is,
        # for validation to name.
        filled_nodes = []
        for node in expanded_nodes:
            node_cls = registry.get(node.get("type", ""))
            data = node.get("data", {})
            params = data.get("params", {}) if isinstance(data, dict) else None
            if node_cls is not None and isinstance(params, dict):
                filled = fill_missing_params(node_cls, params)
                if filled is not params:
                    node = {**node, "data": {**data, "params": filled}}
            filled_nodes.append(node)
        expanded_nodes = filled_nodes

    entry_ids = find_entry_points(expanded_nodes, expanded_edges)
    if not entry_ids:
        raise GraphValidationError("Graph has no entry points")

    executable_ids = reachable_from_entry_points(entry_ids, expanded_edges)

    # Preserve Start markers whose trigger targets are executable so the
    # validation pass sees the same entry points.
    for edge in expanded_edges:
        if (
            edge.get("type", "data") == "trigger"
            and edge["target"] in executable_ids
        ):
            executable_ids.add(edge["source"])

    # `outermost_of` depends only on `internal_to_preset`, which the loop
    # below never modifies -- computed once rather than on every iteration.
    #
    # Grouped by the OUTERMOST container, not the immediately enclosing
    # one. Under nesting the only reachable node may be `blk/nest/mul`,
    # whose immediate container is `blk/nest`; grouping there retains
    # `nest`'s own contents and prunes the roots sitting directly inside
    # `blk`, so how deeply a user happened to nest a block would decide
    # whether its roots survive.
    outermost_of = {
        internal_id: outermost_container(internal_id, internal_to_preset)
        for internal_id in internal_to_preset
    }

    # Two rescue passes, iterated to a fixpoint (#201). Forward reachability
    # only ever walks from a node already known executable to what it
    # FEEDS -- a root with no INCOMING edge of its own (Dataset, Loss, the
    # head of a transform chain) is never the source side of that walk, so
    # it gets pruned even though something reachable has a port -- required
    # OR optional, this does not check which -- wired to its output. Both
    # passes below retain such a root once something it feeds survives;
    # iterating them together (rather than picking a fixed order) handles a
    # root that is itself inside a preset, or a preset sibling that itself
    # depends on an outside root, without having to prove one pass always
    # finishes what the other would still need to do.
    while True:
        before = len(executable_ids)

        # A container is one logical unit. If any internal node is
        # reachable, retain all sibling roots (for example Dataset and Loss
        # in a training preset) -- they have no incoming edge, so
        # reachability alone would prune them out of a block the user did
        # ask to run.
        containers_to_include = {
            container
            for internal_id, container in outermost_of.items()
            if internal_id in executable_ids
        }
        executable_ids.update(
            internal_id
            for internal_id, container in outermost_of.items()
            if container in containers_to_include
        )

        # A training graph built from plain nodes -- no preset, no
        # subgraph -- has the identical shape: `Dataset`, `Loss`, and the
        # head of each transform chain have no incoming edge at all and are
        # not part of any container, so the rescue above never sees them.
        # Retain every node that feeds a DATA edge into something already
        # executable -- the same "one logical unit" reasoning as the
        # container rescue above, applied to an ordinary wired connection
        # instead of a preset boundary. A root pulled in this way runs
        # unconditionally, with no trigger of its own, exactly like a
        # rescued preset sibling already does today (topological
        # scheduling only orders by DATA edges; trigger edges are markers,
        # not a precondition to run -- see topological_sort/_levels).
        for edge in expanded_edges:
            if (
                edge.get("type", "data") == "data"
                and edge["target"] in executable_ids
            ):
                executable_ids.add(edge["source"])

        if len(executable_ids) == before:
            break

    executable_nodes = [
        node for node in expanded_nodes if node["id"] in executable_ids
    ]
    executable_edges = [
        edge
        for edge in expanded_edges
        if edge["source"] in executable_ids and edge["target"] in executable_ids
    ]

    errors = validate_graph(
        executable_nodes,
        executable_edges,
        preset_fallback=preset_fallback,
    )
    if errors:
        raise GraphValidationError("; ".join(errors))

    # After validation, so an unselected branch is checked like the rest.
    from ..nodes.dataflow.switch_node import unselected_node_ids

    left_out = unselected_node_ids(executable_nodes, executable_edges, registry)
    if left_out:
        if unselected_ids is not None:
            unselected_ids.extend(
                node["id"] for node in executable_nodes if node["id"] in left_out
            )
        executable_nodes = [n for n in executable_nodes if n["id"] not in left_out]
        executable_edges = [
            e for e in executable_edges
            if e["source"] not in left_out and e["target"] not in left_out
        ]

    return executable_nodes, executable_edges, internal_to_preset


#: How one internal node's terminal status contributes to the status its
#: CONTAINER (preset box or subgraph instance) reports (#260). The highest
#: rank any internal reached wins, so the box answers the only question the
#: user is actually asking of it -- "did this thing do anything?" -- and the
#: three answers are distinguishable instead of all being "completed":
#:
#:  - ``completed`` (2) beats everything: one node that really ran means the
#:    box really ran. A MIXED box (some cached, some executed) is genuinely
#:    a box that did work, so it must not be demoted to ``cached``.
#:  - ``skipped`` (1) beats ``cached``: ``skipped`` is emitted in exactly one
#:    place (``_execute_single_node``, "skipped: upstream node failed") and it
#:    means a node was NOT ATTEMPTED because something upstream blew up. That
#:    is strictly worse news than a cache hit, and reporting the box as
#:    ``cached`` would claim a complete, reusable result when a piece of it is
#:    missing. Note that a failure INSIDE the box already settles it as
#:    ``error`` below and stops the done-count from ever filling, so the case
#:    that reaches here is the one where the failing node was OUTSIDE: the
#:    whole box was passed over, and ``skipped`` says so.
#:  - ``cached`` (0) is what is left: every single internal was a cache hit,
#:    so nothing executed. This is the case #260 is about.
_CONTAINER_STATUS_RANK: dict[str, int] = {
    "cached": 0,
    "skipped": 1,
    "completed": 2,
}
#: Rank -> the status the container emits. Inverse of the map above.
_CONTAINER_RANK_STATUS: dict[int, str] = {
    rank: status for status, rank in _CONTAINER_STATUS_RANK.items()
}


#: How often a node that may be abandoned re-checks the stop flag while its
#: thread is blocked. Short against "I pressed Stop", long against a spin.
_ABANDON_POLL_S = 0.2

#: Threads set aside for nodes that may be abandoned at Stop. They are NOT
#: the event loop's default executor, which every other node runs on: an
#: abandoned call keeps its thread until the library gives up, and with a
#: shared pool enough Stops on hung downloads would leave no thread for any
#: node at all, so every later run would wait forever. Here they can only
#: use up their own pool, and once every thread in it is held by an
#: abandoned call the next such node fails at once with
#: :class:`AbandonedCallsBusy` instead of queueing behind them.
ABANDONABLE_MAX_THREADS = 4

#: Executor calls abandoned by a Stop and not yet returned. Process-wide;
#: read by :func:`abandoned_node_calls` for admission, the seeded-run
#: notice and tests.
_abandoned_lock = threading.Lock()
_abandoned: set[str] = set()
_abandonable_executor: concurrent.futures.ThreadPoolExecutor | None = None


def abandoned_node_calls() -> int:
    """How many abandoned node calls are still running in the background."""
    with _abandoned_lock:
        return len(_abandoned)


def _abandonable_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _abandonable_executor
    with _abandoned_lock:
        if _abandonable_executor is None:
            _abandonable_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=ABANDONABLE_MAX_THREADS,
                thread_name_prefix="codefyui-abandonable")
        return _abandonable_executor


class AbandonedCallsBusy(RuntimeError):
    """Every thread for abandonable nodes is held by a call a Stop left behind.

    ``code`` and ``params`` follow the coded-refusal shape
    (``run_service._CodedRefusal``) so a client can word it itself.
    """

    code = "background_calls_busy"

    def __init__(self, running: int, limit: int) -> None:
        super().__init__(
            f"{running} dataset download(s) or preparation(s) stopped earlier "
            f"are still running in the background and hold every thread set "
            f"aside for them (limit {limit}). This node needs one of those "
            "threads. Run again once they finish (a network call ends when "
            "its library gives up), or restart the server to end them now.")
        self.params = {"running": running, "limit": limit}


async def _await_node_call(loop: asyncio.AbstractEventLoop, fn: Any,
                           context: ExecutionContext | None,
                           abandon_on_cancel: bool, node_id: str) -> Any:
    """Run *fn* in an executor; give up on it at Stop if allowed.

    A node whose class sets ``ABANDON_ON_CANCEL = True`` is one stuck in a
    single blocking call that never reads ``should_stop()`` and holds
    nothing the rest of the run depends on: a dataset download or prepare
    (``load_dataset``, ``kagglehub``, a torchvision download) hanging on an
    offline connect with retries. Python cannot interrupt that thread, so a
    Stop used to wait for the call to return, which kept the run
    ``running`` and its queue slot and seeded-run gate taken for as long as
    the network library kept retrying.

    For such a node the engine stops AWAITING the thread once the stop flag
    is set and raises ``CancellationError``, so the run unwinds and files
    ``cancelled`` at once. The thread is not killed: it finishes in the
    background, and its result (or exception) is retrieved and dropped,
    never written anywhere. What it can still hold is its own: memory, a
    socket, a partial file in the dataset cache (the libraries write to a
    temporary name and rename, so a half download is not read as whole),
    and one thread of the separate abandonable pool
    (:data:`ABANDONABLE_MAX_THREADS`), never one of the default executor's.
    It does NOT hold the run's queue slot or the seeded-run gate, which are
    released by the unwind. It can still draw from the process-global RNGs
    if the library does, so a seeded run that runs while one is alive is
    told so in its own log (see ``execute_graph``).

    Stop wins a tie. If the call finished in the same poll interval in
    which the stop flag was set, its result (or its exception) is dropped
    and ``CancellationError`` raised, as if it had not finished: the user
    pressed Stop and the run is filed ``cancelled`` either way, and a
    dataset call's real product (the files in the dataset cache) is on disk
    regardless. Only an abandonable node is treated so; a cooperative node
    returns what it has, flagged ``interrupted``.

    Every other node keeps the cooperative wait: a training loop polls the
    flag and writes an interrupt checkpoint on its way out, and abandoning
    it would lose that checkpoint.
    """
    if not abandon_on_cancel or context is None:
        return await loop.run_in_executor(None, fn)
    if context.cancelled:
        raise CancellationError()
    busy = abandoned_node_calls()
    if busy >= ABANDONABLE_MAX_THREADS:
        raise AbandonedCallsBusy(busy, ABANDONABLE_MAX_THREADS)
    work = _abandonable_pool().submit(fn)
    future = asyncio.wrap_future(work, loop=loop)
    while True:
        done, _pending = await asyncio.wait({future}, timeout=_ABANDON_POLL_S)
        if not context.cancelled:
            if done:
                return future.result()
            continue
        if done:
            if not future.cancelled():
                future.exception()  # retrieved and dropped: Stop wins a tie
            raise CancellationError()
        # Late outcome copied onto the asyncio future: retrieve it so asyncio
        # does not log "exception was never retrieved".
        future.add_done_callback(
            lambda fut: None if fut.cancelled() else fut.exception())
        # A call still queued behind busy threads never starts at all, and
        # holds nothing.
        if work.cancel():
            raise CancellationError()
        token = f"{id(work)}:{node_id}"
        with _abandoned_lock:
            _abandoned.add(token)

        def _drop_late_result(_work: Any, token: str = token) -> None:
            # Runs in the worker thread when the call finally returns.
            with _abandoned_lock:
                _abandoned.discard(token)
            logger.info("abandoned node %s returned after its run was "
                        "cancelled; its result was dropped", node_id)

        work.add_done_callback(_drop_late_result)
        logger.warning(
            "node %s did not return after Stop; the run is cancelled "
            "and the call is left to finish in the background", node_id)
        raise CancellationError()


def aliases_by_target(
    output_aliases: dict[tuple[str, str], tuple[str, str]],
) -> dict[tuple[str, str], list[tuple[str, str]]]:
    """Group aliased ports by the port that actually produces their value.

    ``output_aliases`` (see :func:`prepare_executable_graph`) is a CHAIN
    under nesting: a block's port names the card inside it, whose port names
    the node inside THAT. Walked to its end here, once per run, so a capture
    costs one lookup and every alias it writes names a port that ran. A ring
    stops at the first port seen twice, as :func:`outermost_container` does.
    """
    grouped: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for alias, target in output_aliases.items():
        seen = {alias}
        while target in output_aliases and target not in seen:
            seen.add(target)
            target = output_aliases[target]
        grouped[target].append(alias)
    return dict(grouped)


async def execute_graph(
    nodes: list[dict],
    edges: list[dict],
    on_progress: Callable[[str, str, dict[str, Any] | None], Any] | None = None,
    context: "ExecutionContext | None" = None,
    error_mode: str = "fail_fast",
    max_retries: int = 0,
    cache: "ExecutionCache | None" = None,
    changed_nodes: list[str] | None = None,
    run_id: str | None = None,
    output_store: "RunOutputStore | None" = None,
    record_outputs: bool = False,
    preset_fallback: dict | None = None,
    on_signal: Callable[[Any], Any] | None = None,
    subgraphs: Any = None,
    on_inner_status: (
        Callable[[str, str, str, dict[str, Any] | None], Any] | None
    ) = None,
    on_expanded: Callable[[list[dict]], Any] | None = None,
    record_artifacts: bool | None = None,
) -> dict[str, Any]:
    """Execute the graph with parallel levels, cancellation, error recovery, and caching.

    Args:
        nodes: Graph node definitions.
        edges: Graph edge definitions.
        on_progress: Callback(node_id, status, data).
        context: ExecutionContext for cancellation support.
        error_mode: 'fail_fast', 'continue', or 'retry'.
        max_retries: Number of retries when error_mode is 'retry'.
        cache: Optional ExecutionCache for skipping unchanged nodes.
        changed_nodes: Optional list of node IDs that changed — force re-execute these (bypass cache).
        run_id: Run identifier used as the key for ``output_store``. Required
            when ``record_outputs`` is True.
        output_store: Optional per-run in-memory store. When ``record_outputs``
            is True, each node's full output is written under ``run_id``.
        record_outputs: When True, capture every node's output into
            ``output_store`` for later retrieval via the REST endpoint.
        preset_fallback: Graph-embedded preset definitions (ID6), consulted
            when the server's preset registry lacks a referenced preset.
        subgraphs: Graph-local subgraph definitions (core#137). Every
            ``subgraph:<id>`` instance node is inlined before anything runs,
            and its internals roll up to the instance in every status event.
        on_signal: Callback for everything a node reports that is NOT a node
            status — ``MetricSignal`` (``context.log_metric``),
            ``ArtifactSignal`` (``context.log_artifact``) and
            ``DroppedSignal`` (the outbox shed load). Called on the loop, one
            at a time, in the order the nodes produced them. Omitting it
            simply discards those signals; only ``RunService`` has somewhere
            durable to put them.
        on_inner_status: Callback(node_id, container_id, status, data) for
            the nodes a container's roll-up hides (#559): every node inside a
            block or preset card, under the id the run gives it
            (``blk/nest/mul``), and every container nested inside another
            (``blk/nest``), rolled up the way the outermost card is.
            ``container_id`` is the outermost card, which ``on_progress``
            still reports exactly as before. When given, a progress frame
            from inside a container goes HERE instead of to ``on_progress``,
            with the inner node's id, so one frame can paint both cards;
            the caller files it under ``container_id``. A node the run
            bypassed is reported once, up front, as ``bypassed`` -- to
            ``on_progress`` at the top level, here inside a container.
            A terminal frame for a node inside a container carries the
            node's own result, as ``on_progress`` does for a top-level node,
            so the caller can show what it produced (#559).
        on_expanded: Callback(nodes), called once before anything runs with
            the node list the run executes: every block and preset card
            replaced by the nodes inside it, under their run ids. A caller
            that has to know what a node inside a container declares (its
            media ports, say) reads it here rather than expanding the graph
            a second time.
        record_artifacts: What ``context.can_record_artifacts()`` answers
            during the run. Left None it is whether ``on_signal`` is given.
            A rank other than 0 of a ``ddp`` run (#792) passes False with an
            ``on_signal`` that forwards warnings only: nothing it logs as an
            artifact lands anywhere, so no node must write such a file.

    A container's own terminal frame (completed, cached, interrupted) carries
    the values on its drawn output ports, read from the nodes inside it that
    produced them, so a card reports a result the way any node does (#559).
    Before, it carried ``None`` and a card's output had no summary at all.

    Progress and metric delivery (#122)
    -----------------------------------
    Nodes report from an executor thread, and until #122 the bridge did
    ``run_coroutine_threadsafe(...).result(timeout=10)`` -- the training
    thread blocked until the loop had persisted the event. Now the bridge
    APPENDS to ``context.outbox`` (bounded, drop-oldest, lock-free from the
    node's point of view) and a single pump task drains it on the loop, so a
    per-batch producer never pays for the consumer.

    One pump, not one per node, because ordering is the whole contract of an
    event log: a single consumer delivers signals in the order they were
    produced, across every node running in parallel. The other half of that
    ordering guarantee is the inline drain right after a node's future
    resolves -- without it a node's queued progress would land AFTER its own
    ``completed``.
    """
    # A new run for state that outlives one: a cached dataset's augmentation
    # wrapper starts its call counters over, as on a fresh run (#603).
    from .seeding import begin_run

    begin_run()
    output_aliases: dict[tuple[str, str], tuple[str, str]] = {}
    bypassed_ids: list[str] = []
    unselected_ids: list[str] = []
    expanded_nodes, expanded_edges, internal_to_preset = prepare_executable_graph(
        nodes,
        edges,
        preset_fallback=preset_fallback,
        subgraphs=subgraphs,
        output_aliases=output_aliases,
        # Every param a node leaves out, at its declared default
        # (fill_missing_params): the cache keys below read what it runs with.
        fill_defaults=True,
        bypassed_ids=bypassed_ids,
        unselected_ids=unselected_ids,
    )
    # Captured port -> the drawn ports that stand for it (#553). Only a
    # recorded run writes captures, so only a recorded run needs it.
    capture_aliases = (
        aliases_by_target(output_aliases)
        if record_outputs and output_store is not None and run_id
        else {}
    )

    if on_expanded is not None:
        await _maybe_await(on_expanded(expanded_nodes))

    levels = topological_levels(expanded_nodes, expanded_edges)
    node_map = {n["id"]: n for n in expanded_nodes}

    # Build edge lookup: target_id -> list of (source_id, source_handle, target_handle)
    incoming: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for edge in expanded_edges:
        incoming[edge["target"]].append(
            (edge["source"], edge.get("sourceHandle", ""), edge.get("targetHandle", ""))
        )

    outputs: dict[str, dict[str, Any]] = {}
    node_errors: dict[str, str] = {}  # node_id -> error message
    node_cache_keys: dict[str, str] = {}  # node_id -> cache key
    force_rerun: set[str] = set(changed_nodes) if changed_nodes else set()

    # When verbose step-trace or backward gradient capture is on, the cache
    # is incompatible (verbose adds __steps__; backward needs grad-tracked
    # tensors). Force re-run everything so the run actually produces the
    # requested data instead of returning a cached stale result.
    if context is not None and (context.verbose or context.backward_mode):
        for n in expanded_nodes:
            force_rerun.add(n["id"])

    # Container aggregation: emit "running" once at start, and one terminal
    # status only when all internal nodes finish -- which of
    # completed/skipped/cached depends on what those internals actually did
    # (see _CONTAINER_STATUS_RANK).
    #
    # `container_of` is resolved ONCE, transitively, and only over ids that are
    # actually in the executable node list. Both halves matter:
    #  - transitively, because `internal_to_preset` is a chain under nesting and
    #    a single lookup answers `blk/nest` -- an id the canvas never had, so
    #    the box the user is watching would sit at `idle` for the whole run
    #    while events go to something unresolvable;
    #  - over executable nodes only, because those intermediate ids ARE keys in
    #    the map. Counting them would inflate `container_total` past the number
    #    of nodes that can ever report, and the `>=` gate below would never
    #    fire -- no "completed" for the container, ever.
    container_of: dict[str, str] = {}
    # The containers between a node and its outermost card, innermost first
    # (#559): `blk/nest/mul` -> [`blk/nest`]. Each rolls up like the outermost
    # one does, and reports to `on_inner_status`, so an open block shows a
    # nested block's card with the status of what ran inside it.
    inner_containers_of: dict[str, list[str]] = {}
    for _node in expanded_nodes:
        _container = outermost_container(_node["id"], internal_to_preset)
        if _container is not None:
            container_of[_node["id"]] = _container
            inner_containers_of[_node["id"]] = containers_between(
                _node["id"], internal_to_preset)
    # container_total[cid] = internal nodes belonging to that container
    # container_done[cid] = internal nodes that have completed/cached/skipped
    # container_started[cid] = True once "running" has been emitted for it
    # container_outcome[cid] = the strongest terminal status seen so far,
    #   as a rank (see _CONTAINER_STATUS_RANK) -- this is what the container
    #   itself reports once every internal node has finished (#260).
    # Keyed by every container a node sits in, nested ones included: the ids
    # are distinct, so one set of counters serves every level.
    container_total: dict[str, int] = defaultdict(int)
    for _node_id, _container in container_of.items():
        container_total[_container] += 1
        if on_inner_status is not None:
            for _inner in inner_containers_of[_node_id]:
                container_total[_inner] += 1
    container_done: dict[str, int] = defaultdict(int)
    container_started: set[str] = set()
    container_outcome: dict[str, int] = {}
    # Boxes an internal 'error'/'interrupted' already settled: an inner_log
    # relay is a 'running' frame, which would repaint such a box as running.
    container_settled: set[str] = set()
    # Held from an internal's count to its box's terminal check, so the
    # inner_log relay's await in between cannot let a sibling settle the box
    # too: one internal's report at a time.
    container_lock = asyncio.Lock()
    # Each container's drawn output ports, walked to the node that produces
    # the value (#559): `blk.out -> blk/nest/b.value`. What a card's terminal
    # frame reports as its own result.
    container_ports: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for _target, _aliases in aliases_by_target(output_aliases).items():
        for _alias_node, _alias_port in _aliases:
            container_ports[_alias_node].append((_alias_port, *_target))

    def _container_result(
        container_id: str, data: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """The values on *container_id*'s drawn output ports, or None.

        A port whose producer did not run (skipped, failed, left out) is
        absent rather than None, as a node's own result never names a port
        it did not produce. ``data`` is the result of the inner node that
        settled the card: its ``__log__`` stays on the frame, since an
        interrupted node's line goes out on that frame and no other.
        """
        result: dict[str, Any] = {}
        for port, producer, producer_port in container_ports.get(container_id, ()):
            produced = outputs.get(producer)
            if produced is not None and producer_port in produced:
                result[port] = produced[producer_port]
        if isinstance(data, dict) and "__log__" in data:
            result["__log__"] = data["__log__"]
        return result or None

    async def _emit_preset_aware(
        node_id: str,
        status: str,
        data: dict[str, Any] | None,
    ) -> None:
        """Emit status to on_progress, aggregating nodes inside a container.

        A container is a preset node or a subgraph instance -- whatever box
        the canvas draws in place of the nodes that expansion produced. Its
        internals (in ``container_of``) roll up into one status:
        - First running/cached -> emit container 'running'
        - Every completed/cached/skipped increments done count; on the last
          one the container emits the WINNING status by
          ``_CONTAINER_STATUS_RANK`` -- 'completed' if anything actually
          ran, 'skipped' if nothing ran and something was passed over,
          'cached' when every internal was a cache hit (#260). Before that
          the box said 'completed' unconditionally, so a preset that did
          nothing at all was indistinguishable from one that trained
        - 'error' emits immediately (the container failed)
        - 'interrupted' likewise: a container whose training node stopped
          early did not complete, so it must never roll up to 'completed'
        - 'progress' passes through as-is with the container ID (so live
          charts still work)
        - the text a completed/cached internal wrote (``__log__``, read into
          ``inner_log``) goes out at once on a container 'running' frame
          (#601), unless an internal already settled the box
        Nodes that are inside no container pass through unchanged.

        Inside a container, ``on_inner_status`` (when given) hears the node
        itself first, then each container nested between it and the card,
        innermost first, and ``on_progress`` hears the card last (#559).
        """
        container_id = container_of.get(node_id)
        if container_id is None:
            # Regular node — pass through
            if on_progress is not None:
                await _maybe_await(on_progress(node_id, status, data))
            return

        # Node inside a container — aggregate
        if status == "progress":
            # Progress events (e.g. training epochs) should be visible live.
            # One frame, so a caller listening for both paints both cards
            # from it: see `on_inner_status`.
            if on_inner_status is not None:
                await _maybe_await(
                    on_inner_status(node_id, container_id, "progress", data))
            elif on_progress is not None:
                await _maybe_await(on_progress(container_id, "progress", data))
            return

        # _roll_up's inner_log relay awaits mid-roll-up: see container_lock.
        async with container_lock:
            if on_inner_status is not None:
                await _maybe_await(
                    on_inner_status(node_id, container_id, status, data))
                for inner in inner_containers_of[node_id]:
                    await _roll_up(inner, status, data, outermost=container_id)
            if on_progress is not None:
                await _roll_up(container_id, status, data)

    async def _roll_up(
        container_id: str,
        status: str,
        data: dict[str, Any] | None,
        outermost: str | None = None,
    ) -> None:
        """The container half of ``_emit_preset_aware``, under ``container_lock``.

        The lock is held across every ``on_progress`` call in here on purpose:
        that is what keeps a box's inner_log relays and its one terminal frame
        in order. So no lock taken inside ``on_progress`` may ever wait on
        ``container_lock``, or the run deadlocks.

        ``outermost`` names the card when ``container_id`` is a container
        nested inside it (#559): that one reports to ``on_inner_status``, and
        relays no ``__log__`` -- the card relays every line already.
        """
        async def emit(status: str, data: dict[str, Any] | None) -> None:
            if outermost is None:
                await _maybe_await(on_progress(container_id, status, data))
            else:
                await _maybe_await(
                    on_inner_status(container_id, outermost, status, data))

        if status in ("error", "interrupted"):
            # Any internal failure or early stop settles the whole container
            container_settled.add(container_id)  # no inner_log relay after this
            # An error frame says what failed; an interrupted one is a
            # result, the card's own -- never the inner node's ports.
            await emit(status, data if status == "error"
                       else _container_result(container_id, data))
            return

        if status == "running":
            if container_id not in container_started:
                container_started.add(container_id)
                await emit("running", None)
            return

        if status in _CONTAINER_STATUS_RANK:
            container_done[container_id] += 1
            # Remember the strongest thing that happened inside this box, so
            # the terminal status below can tell "it trained" from "every
            # node was a cache hit" (#260).
            rank = _CONTAINER_STATUS_RANK[status]
            if rank > container_outcome.get(container_id, -1):
                container_outcome[container_id] = rank
            # Make sure "running" was emitted at least once. Kept even for a
            # fully-cached box: whether the box will settle 'cached' is not
            # knowable until its LAST internal reports, so the alternative is
            # to withhold every status until then and leave the node at
            # 'idle' while its internals work.
            if container_id not in container_started:
                container_started.add(container_id)
                await emit("running", None)
            # What the node wrote (a Print's line, a TrainingLoop note) goes
            # out now, on the box the canvas draws (#601): in order among the
            # other nodes' lines, and safe from a later failure in the box --
            # the terminal frame would hold every line until the whole box
            # finished. The text is the node's own, as the exported script
            # prints it.
            inner_log = data.get("__log__") if isinstance(data, dict) else None
            if (inner_log and outermost is None
                    and container_id not in container_settled):
                await emit("running", {"__log__": inner_log})
            if container_done[container_id] >= container_total[container_id]:
                terminal = _CONTAINER_RANK_STATUS[container_outcome[container_id]]
                await emit(terminal, _container_result(container_id))

    # A SEEDED run is a SERIAL run (#134). Per-node seeding below sets the
    # PROCESS-GLOBAL RNGs, and two nodes running concurrently would reseed
    # each other mid-execute -- the same seed would then give a different
    # answer on every scheduling, which is the precise opposite of what a
    # seed is for. Reproducibility beats the throughput of a graph whose
    # independent branches could have overlapped; an unseeded run is
    # unaffected and keeps its parallelism.
    max_workers = context.max_workers if context else 4
    if context is not None and context.seed is not None:
        max_workers = 1
    semaphore = asyncio.Semaphore(max_workers)

    # Deterministic kernels are a process-wide torch setting, not a per-call
    # argument, so they are applied once for the whole run and — since
    # #188's review — TAKEN BACK when it ends. The scope is entered
    # unconditionally, not only when determinism was requested: a
    # ``TrainingLoop`` whose own ``deterministic`` param is on would
    # otherwise latch the setting for every later run in the server, so
    # merely opening someone else's saved graph would change how the next
    # one computes.
    wants_determinism = context is not None and context.deterministic

    # ── worker-thread → loop delivery ────────────────────────────────────
    #
    # A context-less run (the device smoke script, a bare execute_graph in a
    # test) still gets an outbox so the progress bridge has one code path;
    # nodes just have no way to reach it, since log_metric hangs off the
    # context.
    outbox = context.outbox if context is not None else EventOutbox()
    outbox.bind(asyncio.get_running_loop())
    if context is not None:
        # A fact about THIS run, not a request: whether anything durable is
        # listening. Nodes read it through ``can_record_artifacts`` before
        # creating a file they would otherwise orphan.
        context.signals_recorded = (on_signal is not None
                                    if record_artifacts is None
                                    else bool(record_artifacts))
    deliver_lock = asyncio.Lock()

    def _signal_node_id(node_id: str | None) -> str | None:
        """Report the container's id, never its internals — as progress does.

        Same transitive resolution as `_emit_preset_aware`: a nested node must
        surface as the box on the canvas, not as the intermediate id that only
        existed between two expansion passes.
        """
        if node_id is None:
            return None
        return container_of.get(node_id, node_id)

    async def _deliver() -> None:
        """Dispatch one drain's worth of signals. Serialised, hence ordered.

        The lock is what makes "one consumer" true even though both the pump
        task and each finishing node call this: they take turns, and a
        caller that finds the queue empty returns immediately.
        """
        async with deliver_lock:
            signals, dropped = outbox.drain()
            if dropped:
                logger.warning(
                    "run %s: dropped %d progress/metric signal(s); the "
                    "producer outran the consumer", run_id or "-", dropped,
                )
                if on_signal is not None:
                    await _maybe_await(on_signal(DroppedSignal(dropped)))
            for signal in signals:
                if isinstance(signal, ProgressSignal):
                    await _emit_preset_aware(
                        signal.node_id, "progress", signal.payload)
                elif on_signal is None:
                    continue
                elif isinstance(signal, MetricSignal):
                    await _maybe_await(on_signal(MetricSignal(
                        name=signal.name, value=signal.value,
                        step=signal.step,
                        node_id=_signal_node_id(signal.node_id))))
                elif isinstance(signal, ArtifactSignal):
                    await _maybe_await(on_signal(ArtifactSignal(
                        kind=signal.kind, path=signal.path, meta=signal.meta,
                        node_id=_signal_node_id(signal.node_id))))
                else:  # pragma: no cover - a node pack's own signal type
                    await _maybe_await(on_signal(signal))

    async def _pump() -> None:
        """Deliver signals while the loop is idle. Lives as long as the run."""
        while True:
            await outbox.wait()
            try:
                await _deliver()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - observability must not kill a run
                logger.warning("signal delivery failed", exc_info=True)

    def _handle_oom(exc: Exception, node_id: str, node_type: str) -> Exception:
        """Recover from an accelerator OOM and rewrite it as a NodeOOMError.

        Order matters. The allocator digest is read FIRST, so it describes
        the failure rather than the cleanup that follows it. Then the two
        things actually worth doing: drop whatever this node had cached
        (those tensors are on the device that just ran out, and they are by
        construction the shape of thing that failed to allocate), and hand
        the caching allocator's free blocks back.

        Neither recovers the run -- it is over -- and that is the point.
        They recover the PROCESS, so the next run the user starts after
        halving their batch size finds the card in the state they expect
        rather than inheriting a fragmented reserve. What cannot be freed
        here is whatever the traceback still holds a reference to; that
        goes when the exception does.
        """
        device = context.device if context is not None else ""
        if not device:
            # A bare ``execute_graph`` (an exported script, a test) has no
            # context and therefore no run device. Naming the current CUDA
            # device keeps the digest and the cleanup pointed at the same
            # place, instead of one of them silently going quiet.
            device = current_cuda_device()
        digest = memory_digest(device)
        dropped = 0
        if cache is not None:
            dropped = cache.clear_node(node_id)
        release_cached_memory(device)
        logger.warning(
            "Node %s (%s) ran out of memory on %s; dropped %d cached "
            "entr%s for it and released the allocator's free blocks.%s",
            node_id, node_type, device or "the current device", dropped,
            "y" if dropped == 1 else "ies",
            f" {digest}" if digest else "",
        )
        return NodeOOMError.from_exception(
            exc, node_id=node_id, node_type=node_type, device=device,
            digest=digest,
        )

    async def _capture(node_id: str, result: dict[str, Any]) -> None:
        """Record a node's outputs, then alias every port that stands for one.

        Each alias is written after the value it names, so a reader that
        finds the alias finds the value -- unless the run was dropped in
        between, and then the read answers 404 (see :class:`CaptureAlias`).
        """
        for port, value in result.items():
            if port.startswith("__"):
                continue
            await output_store.put(run_id, node_id, port, value)
            for alias_node, alias_port in capture_aliases.get((node_id, port), ()):
                await output_store.put(
                    run_id, alias_node, alias_port, CaptureAlias(node_id, port))

    # Said at most once per run: see ``_note_unreproducible_seed``.
    seed_notice_sent = False

    def _note_unreproducible_seed() -> None:
        """Tell a seeded run, in its own log, when its numbers may not repeat.

        A dataset call a Stop abandoned (``_await_node_call``) runs on
        outside every gate and may draw from the process-global RNGs while
        this seeded run uses them. Waiting for it is not offered, because
        it can be a download hanging for many minutes, which is what
        abandoning it was for; so the run goes ahead and says so where the
        user reads it (the Runs panel's warning line, kind
        ``seed_not_guaranteed``), not only in the server log.
        """
        nonlocal seed_notice_sent
        if seed_notice_sent or context is None:
            return
        busy = abandoned_node_calls()
        if not busy:
            return
        seed_notice_sent = True
        context.log_warning(
            "seed_not_guaranteed",
            f"{busy} dataset call(s) stopped in an earlier run were still "
            "running in the background when this seeded run used its "
            "random numbers. If one of them drew random numbers too, this "
            "run's results may not repeat exactly with the same seed. Run "
            "it again once they finish to be sure.")

    async def _execute_single_node(node_id: str) -> None:
        """Execute one node with cancellation, caching, and error recovery."""
        if context and context.cancelled:
            raise CancellationError()

        node_def = node_map[node_id]
        node_type = node_def["type"]
        params = node_def.get("data", {}).get("params", {})

        node_cls = registry.get(node_type)
        if not node_cls:
            from .mods import unloaded_reason

            why = unloaded_reason(node_type)
            raise GraphValidationError(f"Unknown node type: {node_type}"
                                       + (f" -- {why}" if why else ""))

        # Gather inputs from upstream edges. Each input has at most one
        # (prepare_executable_graph refuses more, #658), so nothing here
        # depends on the order of the edge list.
        inputs: dict[str, Any] = {}
        has_failed_input = False
        for src_id, src_handle, tgt_handle in incoming.get(node_id, []):
            if src_id in node_errors:
                has_failed_input = True
                break
            if src_id in outputs and src_handle in outputs[src_id]:
                inputs[tgt_handle] = outputs[src_id][src_handle]

        # Skip if upstream failed (in continue/retry mode)
        if has_failed_input:
            node_errors[node_id] = "skipped: upstream node failed"
            await _emit_preset_aware(node_id, "skipped", None)
            return

        # Check cache (skip for force-rerun nodes from partial re-execution).
        # Nodes opt out via cacheable=False when their recorded outputs stop
        # describing what they did -- drifting weights, a live model or
        # optimizer handle something downstream mutates, or a side effect
        # no output carries. See ``BaseNode.cacheable`` for the four cases.
        #
        # Important: if ANY upstream is non-cacheable, *this* node also cannot
        # be safely cached for this run. The cache key only encodes upstream
        # *cache keys*, not their actual output tensors — so a non-cacheable
        # upstream that produces different shapes between runs would still
        # generate the same downstream cache key, returning a stale tensor.
        # Propagate the non-cacheability instead of silently dropping the
        # upstream from the key.
        node_cacheable = getattr(node_cls, "cacheable", True)
        upstream_all_cached = all(
            src_id in node_cache_keys
            for src_id, _, _ in incoming.get(node_id, [])
        )
        if cache is not None and node_cacheable and upstream_all_cached:
            # One entry per EDGE, carrying both handles -- not one per
            # upstream node (#360). A bare source key says only WHICH node
            # feeds this one, so two sibling Visualizes reading `chunk_0`
            # and `chunk_1` off the same Split hashed identically and the
            # second was served the first's image on every re-run; ditto
            # MatMul(a=A,b=B) vs MatMul(a=B,b=A), which returned each
            # other's numbers with no error. compute_key still sorts these,
            # which normalises edge ORDER while the port pair survives.
            upstream_keys = [
                cache.upstream_ref(tgt_handle, src_handle,
                                   node_cache_keys[src_id])
                for src_id, src_handle, tgt_handle in incoming.get(node_id, [])
            ]
            # #144/#145: a node whose output depends on external state a
            # path param only NAMES (not contains) folds a cheap descriptor
            # of that state in here, so a change on disk changes the key.
            # None for every node that does not override the hook.
            fingerprint = node_cls.cache_fingerprint(params)
            cache_key = cache.compute_key(
                node_type, params, upstream_keys,
                device=context.device if context is not None else "cpu",
                fingerprint=fingerprint,
                # The seed this node is seeded with below: on a seeded run
                # what it draws depends on the run seed AND its own id, so
                # both belong in its key. None when unseeded, as before.
                seed=context.derive_seed(node_id) if context is not None else None,
            )
            node_cache_keys[node_id] = cache_key
            if node_id not in force_rerun:
                cached = cache.get(cache_key)
                if cached is not None:
                    outputs[node_id] = cached
                    # Even on cache hit, capture outputs so the Teaching
                    # Inspector can fetch them. Without this the first run
                    # with Rec OFF primes the cache and a subsequent run
                    # with Rec ON finds nothing to fetch.
                    if record_outputs and output_store is not None and run_id:
                        await _capture(node_id, cached)
                    await _emit_preset_aware(node_id, "cached", cached)
                    return

        await _emit_preset_aware(node_id, "running", None)

        attempts = max_retries + 1 if error_mode == "retry" else 1
        last_error: Exception | None = None
        #: Captured INSIDE the handler. ``traceback.format_exc()`` read
        #: after the ``except`` block has exited returns the string
        #: "NoneType: None", because CPython restores the exception state
        #: on the way out -- so the DEBUG traceback below used to be that
        #: placeholder for every failure, including the out-of-memory one
        #: this release goes out of its way to make legible.
        last_traceback: str | None = None

        for attempt in range(attempts):
            if context and context.cancelled:
                raise CancellationError()
            try:
                async with semaphore:
                    instance = node_cls()
                    loop = asyncio.get_event_loop()

                    # Thread-safe progress bridge: worker thread → outbox →
                    # the loop-side pump. NON-BLOCKING since #122; a node
                    # reporting every batch must not be paced by sqlite.
                    def _progress_bridge(data: dict) -> None:
                        if on_progress:
                            outbox.put(ProgressSignal(node_id=node_id,
                                                      payload=data))

                    # Tell stateful nodes which node-id they belong to.
                    #
                    # On a PER-NODE VIEW of the context, not the shared one
                    # (#253). ``current_node_id`` used to be assigned here
                    # and read much later, inside the worker thread, with an
                    # ``await`` in between -- so on an unseeded run, where
                    # ``max_workers`` is 4, the sibling that acquired the
                    # semaphore next overwrote the field before this node's
                    # thread ever read it, and `StatefulModuleMixin` filed
                    # the node's weights under a DIFFERENT node's id. It
                    # never showed up because a seeded run is a serial run
                    # (see ``max_workers`` above) and the stateful nodes that
                    # existed were all mid-chain, one per level.
                    #
                    # ``copy.copy`` and not ``replace``/``deepcopy``: every
                    # collaborator on the context -- the stop event, the
                    # outbox, ``node_state_store``, ``grad_targets`` -- must
                    # stay the SAME object, so cancellation, logging and
                    # gradient capture are unaffected. Only the scalar field
                    # differs per node.
                    node_context = context
                    if context is not None:
                        node_context = copy.copy(context)
                        node_context.current_node_id = node_id

                    # Per-node seeding (#134). Every node starts from a seed
                    # derived from (run seed, node id), so its weight init,
                    # dropout mask and shuffle order depend on the run seed
                    # and its own identity -- never on what the rest of the
                    # graph drew first. Re-applied on every RETRY attempt
                    # too, so a retried node re-runs from the same state
                    # rather than continuing the failed attempt's stream.
                    if context is not None and context.seed is not None:
                        _seed_node_rngs(context.derive_seed(node_id))
                        _note_unreproducible_seed()

                    fn = functools.partial(
                        invoke_node,
                        instance,
                        inputs,
                        params,
                        progress_callback=_progress_bridge,
                        context=node_context,
                    )
                    result = await _await_node_call(
                        loop, fn, context,
                        bool(getattr(node_cls, "ABANDON_ON_CANCEL", False)),
                        node_id)
                    # Everything this node queued goes out BEFORE its
                    # terminal status, which the queue alone does not
                    # guarantee: the pump might not have been scheduled yet.
                    #
                    # Guarded like the pre-#122 bridge's swallowed
                    # ``future.result(timeout=10)``: a failure to REPORT on a
                    # node that has already produced its result must not
                    # bubble into the retry path below and train the whole
                    # thing over again.
                    try:
                        await _deliver()
                    except asyncio.CancelledError:
                        raise
                    except Exception:  # noqa: BLE001
                        logger.warning(
                            "signal delivery failed after node %s", node_id,
                            exc_info=True)
                outputs[node_id] = result
                # A3: capture floating tensors for the upcoming backward pass.
                if context is not None and getattr(context, "backward_mode", False):
                    attach_retain_grad(result, context.grad_targets, node_id, "")
                    # The empty initial port name yields keys like
                    # ``(node_id, "tensor")`` for ``result["tensor"]`` —
                    # see attach_retain_grad's recursion through dict keys.
                # A node that stopped on ``context.should_stop()`` returns
                # partial outputs and says so. Computed HERE, above the put,
                # because a partial result must never be cached: the cache
                # has no idea it is partial, so the next Run would serve
                # those few rows as ``cached`` -- reading, to the learner,
                # as the finished answer to a graph that was never finished.
                interrupted = (isinstance(result, dict)
                               and bool(result.get(INTERRUPTED_KEY)))
                if (cache is not None and node_cacheable
                        and node_id in node_cache_keys and not interrupted):
                    # ``node_id`` is carried so an out-of-memory failure can
                    # drop exactly this node's cached results (#135) rather
                    # than the whole cache or nothing at all.
                    cache.put(node_cache_keys[node_id], result, node_id)
                if record_outputs and output_store is not None and run_id:
                    await _capture(node_id, result)
                    # Expand __steps__ from instrumented nodes into individual
                    # entries so the Teaching Inspector can fetch them via the
                    # standard /api/execution/outputs/{run_id}/{node_id}/{port}
                    # endpoint, with metadata accessible via __steps_index.
                    raw_steps = result.get("__steps__")
                    if raw_steps:
                        for i, step in enumerate(raw_steps):
                            if not isinstance(step, Step):
                                continue
                            for tname, tensor in step.tensors.items():
                                await output_store.put(
                                    run_id, node_id, f"__step__{i}__{tname}", tensor
                                )
                            await output_store.put(
                                run_id, node_id, f"__step__{i}__meta",
                                {
                                    "name": step.name,
                                    "description": step.description,
                                    "scalars": step.scalars,
                                    "tensor_keys": list(step.tensors.keys()),
                                },
                            )
                # Same flag, one decision: what was not cached is exactly
                # what did not complete.
                terminal = "interrupted" if interrupted else "completed"
                await _emit_preset_aware(node_id, terminal, result)
                return
            except CancellationError:
                raise  # a Stop, never a failure to retry or report
            except Exception as e:
                last_traceback = traceback.format_exc()
                if is_out_of_memory(e):
                    last_error = _handle_oom(e, node_id, node_type)
                    # Never retried. The same allocation on the same device
                    # gets the same answer, and the only thing a retry adds
                    # is another few seconds before the user sees the
                    # message telling them what to change. Auto-shrinking
                    # the batch instead was considered and rejected: it
                    # would change the numbers a run produces without
                    # saying so, so the same graph would mean two different
                    # things depending on how much VRAM happened to be free.
                    break
                last_error = e
                if attempt < attempts - 1:
                    await asyncio.sleep(0.5 * (attempt + 1))  # backoff

        # All attempts failed
        assert last_error is not None
        # `str(exc)` never contains the exception's class name -- str(KeyError('tensor'))
        # is "'tensor'". The UI's beginner-friendly error mapping used to scan for a
        # "KeyError:" prefix that this payload could not produce, so every rule in it
        # was unreachable. Send the type as its own field instead of asking the client
        # to recover it from the message shape.
        error_detail: dict[str, Any] = {
            "error": str(last_error),
            "error_type": type(last_error).__name__,
        }
        # A plain-language explanation for the failures a beginner meets
        # first (error_hints.py): an id and a few values, never wording.
        # Additive -- a client that does not know the field ignores it.
        hint = _error_hint(last_error, node_cls, node_type, params, inputs)
        if hint is not None:
            error_detail["hint"] = hint
        if settings.DEBUG and last_traceback:
            error_detail["traceback"] = last_traceback
        if error_mode == "fail_fast":
            await _emit_preset_aware(node_id, "error", error_detail)
            raise last_error
        else:
            # continue or retry-exhausted
            node_errors[node_id] = str(last_error)
            await _emit_preset_aware(node_id, "error", error_detail)

    def _error_hint(exc: BaseException, node_cls: Any, node_type: str,
                    params: dict[str, Any], inputs: dict[str, Any]) -> dict | None:
        try:
            ports = [p.name for p in node_cls.define_inputs_dynamic(params)]
        except Exception:  # noqa: BLE001 - a hint is never worth an exception
            ports = None
        return classify_error(
            exc, node_type=node_type, params=params,
            input_meta=describe_inputs(inputs), input_ports=ports,
            provided_inputs=list(inputs),
        )

    def _input_values(node_id: str) -> Iterable[Any]:
        """The values *node_id* is about to receive, as gathered above."""
        for src_id, src_handle, _ in incoming.get(node_id, []):
            produced = outputs.get(src_id)
            if produced is not None and src_handle in produced:
                yield produced[src_handle]

    async def _execute_in_turn(
        group: list[str],
    ) -> list[BaseException | None]:
        """Run *group* one node after another; one outcome per node.

        A failure does not stop the rest of the group, the way a failing
        sibling never stopped the others in a level: the caller decides
        what to raise once the whole level has finished.
        """
        outcomes: list[BaseException | None] = []
        for node_id in group:
            try:
                await _execute_single_node(node_id)
            except CancellationError as exc:
                # The rest of the group would only raise it again.
                outcomes.extend([exc] * (len(group) - len(outcomes)))
                break
            except Exception as exc:  # noqa: BLE001 - reported by the caller
                outcomes.append(exc)
            else:
                outcomes.append(None)
        return outcomes

    # Entered by hand rather than with a ``with`` block so the whole body
    # below keeps its indentation; the paired exit lives in the ``finally``
    # that already owns this function's teardown.
    #
    # Hand-entering means the pairing is not the language's job any more,
    # so every statement between the two has to be looked at (#190). The
    # cost of getting it wrong went UP when the scope became refcounted:
    # a skipped exit used to cost one run its restore, whereas now the
    # depth does not return to 0, so ``use_deterministic_algorithms`` stays
    # at the failed run's setting and every LATER scope's baseline capture
    # is suppressed as well (see ``seeding.deterministic_scope``).
    #
    # How far that actually reaches, measured rather than assumed, because
    # #190 overstates it: ``deterministic_scope`` is a generator-based
    # context manager, so once the traceback holding this frame is released
    # CPython finalises the suspended generator and runs the very
    # ``finally`` that was skipped. The window is therefore however long
    # something holds the traceback -- a stored exception, an unretrieved
    # task -- not the life of the process. Still worth closing: it is a
    # process-global setting whose correctness would otherwise rest on an
    # interpreter detail nothing here states, and which no implementation
    # without prompt refcounting provides.
    determinism = deterministic_scope(wants_determinism)
    determinism.__enter__()

    # Gap 1: outside the try below, and ``create_task`` raises RuntimeError
    # on a loop that is closing. ``BaseException`` because a leaked depth
    # outlives whatever is being torn down.
    try:
        pump_task = asyncio.create_task(_pump(),
                                        name=f"outbox-pump:{run_id or '-'}")
    except BaseException:
        determinism.__exit__(None, None, None)
        raise

    try:
        # A bypassed node never runs and so never reports (#559): said once,
        # before anything runs, so no view waits on it as if it were queued.
        # A node a Switch's param does not select is left out the same way
        # (#656), and said the same way.
        for left_out_id, status in (
            *((node_id, "bypassed") for node_id in bypassed_ids),
            *((node_id, "unselected") for node_id in unselected_ids),
        ):
            container_id = outermost_container(left_out_id, internal_to_preset)
            if container_id is None:
                if on_progress is not None:
                    await _maybe_await(
                        on_progress(left_out_id, status, None))
            elif on_inner_status is not None:
                await _maybe_await(on_inner_status(
                    left_out_id, container_id, status, None))
        # A block or preset card with nothing left to run inside it never
        # rolls up a status of its own, so it says "unselected" too.
        if on_progress is not None:
            emptied = {
                container
                for node_id in unselected_ids
                if (container := outermost_container(node_id, internal_to_preset))
                and container_total.get(container, 0) == 0
            }
            for container in sorted(emptied):
                await _maybe_await(on_progress(container, "unselected", None))

        # Before the forward pass: zero any accumulated gradients on persisted
        # modules so backward_mode doesn't keep summing across runs.
        if context is not None and getattr(context, "backward_mode", False):
            zero_module_grads(context.node_state_store, context.graph_id)

        # One model trained by several nodes (#696). Legal, so it is said
        # and the run goes on; the arms take turns on the shared module.
        for note in shared_model_training_warnings(
                expanded_nodes, expanded_edges):
            emit_advisory(note, kind="shared_model_training", prefix="",
                          context=context, logger=logger)

        # Execute level by level
        for level in levels:
            if context and context.cancelled:
                raise CancellationError()

            if len(level) == 1:
                await _execute_single_node(level[0])
            else:
                # Run independent nodes in this level concurrently, except
                # nodes handed the same live model or optimizer, which take
                # turns in level order (#696). A seeded run is serial
                # already, and keeps its one-task-per-node schedule.
                groups = (
                    [[nid] for nid in level] if max_workers == 1
                    else shared_handle_groups(level, _input_values)
                )
                tasks = [asyncio.create_task(_execute_in_turn(group))
                         for group in groups]
                gathered = await asyncio.gather(*tasks, return_exceptions=True)
                # Back in level order, one outcome per node, so the first
                # failure raised below is the one it always was.
                outcome: dict[str, BaseException | None] = {}
                for group, group_result in zip(groups, gathered):
                    if isinstance(group_result, BaseException):
                        outcome.update(dict.fromkeys(group, group_result))
                    else:
                        outcome.update(zip(group, group_result))
                results = [outcome[nid] for nid in level]
                for i, result in enumerate(results):
                    if isinstance(result, CancellationError):
                        raise result
                    if isinstance(result, Exception):
                        if error_mode == "fail_fast":
                            # Cancel remaining tasks
                            for t in tasks:
                                t.cancel()
                            raise result

        # A stop that arrived during the LAST level has no next iteration to
        # be caught by (#122). Without this, a graph whose final node is the
        # training loop would return normally and the run would be filed
        # ``succeeded`` — after the user pressed Stop and the node returned
        # partial results saying so.
        if context and context.cancelled:
            raise CancellationError()

        # A3: post-forward backward pass + gradient capture.
        if (
            context is not None
            and getattr(context, "backward_mode", False)
            and run_id
            and output_store is not None
        ):
            target = select_backward_target(
                expanded_nodes,
                outputs,
                auto_backward=getattr(context, "auto_backward", False),
            )
            if target is not None:
                loss, _label = target
                try:
                    run_backward(loss)
                    await capture_grads(
                        context.grad_targets,
                        context.node_state_store,
                        context.graph_id,
                        run_id,
                        output_store,
                    )
                except Exception as exc:  # backward errors shouldn't kill the run
                    logger.warning("backward pass failed: %s", exc)

        return outputs
    finally:
        # Unbind first (sync, cannot fail), then flush what is still queued
        # BEFORE stopping the pump: a run that unwound on cancellation has
        # the interrupt checkpoint's artifact signal sitting in the outbox,
        # and losing it would mean a checkpoint on disk that no run row
        # knows about.
        #
        # This flush is the second half of ArtifactSignal's tail-safety
        # obligation (see its docstring). Drop-oldest means the newest
        # survive, so a signal whose loss has consequences outside
        # observability must be queued LAST by its producer and drained
        # here; nothing may be enqueued after this point.
        outbox.unbind()
        try:
            await _deliver()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a lost event must not mask the outcome
            logger.warning("final signal flush failed", exc_info=True)
        finally:
            # Gap 2: ``await pump_task`` re-raises anything ``_pump`` died
            # of that is not CancelledError, and the exit used to be its
            # PEER rather than its finally — so the comment below ("nothing
            # above can skip it") was true of the outer chain and false of
            # the three lines it sat under. ``_pump`` catches Exception
            # around ``_deliver`` but not around its own ``outbox.wait()``,
            # and never catches BaseException at all, so the path is narrow
            # rather than closed.
            try:
                pump_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await pump_task
            finally:
                # Hand determinism back to whatever the process had before
                # this run. Last, and now genuinely unskippable.
                determinism.__exit__(None, None, None)


async def _maybe_await(val: Any) -> Any:
    if asyncio.iscoroutine(val):
        return await val
    return val


# Annotation-only imports: these two would close an import cycle at module
# level. ``execution_context`` no longer needs to be one of them — #122 needs
# ``EventOutbox`` and the signal types at RUNTIME here, and that module
# imports nothing from this one.
if False:  # TYPE_CHECKING
    from .cache import ExecutionCache
    from .run_output_store import RunOutputStore
