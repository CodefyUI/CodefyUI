from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# ``app.core.device_utils`` and ``app.core.seeding`` import only the
# standard library at module load, so the device vocabulary and the seed
# bound are taken from their definitions at no import-order risk. A second
# copy here is how the run path and the save/export path drift apart.
# (``run_service`` also exports ``DEVICE_PATTERN``; importing it from there
# would drag the graph engine and the run store into every schema import.)
from ..core.device_utils import DEVICE_PATTERN
from ..core.seeding import MAX_SEED


class PortDefinitionSchema(BaseModel):
    name: str
    data_type: str
    description: str = ""
    optional: bool = False


class ParamDefinitionSchema(BaseModel):
    name: str
    param_type: str
    default: Any = None
    description: str = ""
    options: list[str] = []
    min_value: float | None = None
    max_value: float | None = None
    # Conditional visibility — forwarded verbatim to the frontend.
    # See ParamDefinition.visible_when for semantics.
    visible_when: dict[str, Any] | None = None
    # Two-tier parameter UI — see ParamDefinition.advanced. Defaults to
    # False so a plugin built against an older host, whose params carry no
    # such flag, keeps every parameter in the basic tier.
    advanced: bool = False
    # Package Center — see ParamDefinition.option_packs. Maps a SELECT
    # option to the optional pack it needs, so the editor can grey out
    # exactly those options instead of disabling the whole parameter.
    option_packs: dict[str, str] | None = None


class NodeDefinition(BaseModel):
    node_name: str
    category: str
    description: str
    # See BaseNode.DETAILS: the longer half of the node's documentation, which
    # only the config panel and Docs tab have room for. Defaulted rather than
    # required, so a plugin or custom node written before the split still
    # validates -- it simply has nothing to add to its summary.
    details: str = ""
    # Search aliases (BaseNode.KEYWORDS merged with node_keywords.py). Empty
    # when there are none; additive, so older clients and plugins ignore it.
    keywords: list[str] = []
    inputs: list[PortDefinitionSchema]
    outputs: list[PortDefinitionSchema]
    params: list[ParamDefinitionSchema]
    # "builtin" | "custom" | "plugin:<id>" — populated from the class's __module__
    # so the frontend can badge plugin-provided nodes and prompt for install
    # when a graph references a node from a plugin that isn't loaded.
    provider: str = "builtin"
    # Package Center — see BaseNode.REQUIRES_PACK. The optional pack this
    # node needs before it can run at all; None for everything the base
    # install already covers.
    requires_pack: str | None = None


class NodeData(BaseModel):
    id: str
    type: str
    position: dict[str, float] = {"x": 0, "y": 0}
    data: dict[str, Any] = {}


class EdgeData(BaseModel):
    id: str
    source: str
    target: str
    sourceHandle: str = ""
    targetHandle: str = ""
    type: Literal["data", "trigger"] = "data"


class SegmentGroupData(BaseModel):
    """Teaching Inspector segment (head/tail node span). Mirrors the
    frontend ``SegmentGroup`` shape so save/load round-trips it verbatim
    instead of silently dropping it."""
    id: str
    headNodeId: str
    tailNodeId: str


class SubgraphPortData(BaseModel):
    """One boundary port of a subgraph (core#137).

    ``port`` is the handle name the INSTANCE node exposes on the canvas;
    ``innerNode``/``innerPort`` say which node inside the definition it
    stands for. Expansion rewrites every edge touching ``port`` into an
    edge touching the inner port, which is what makes a collapsed graph
    execute identically to the graph it was collapsed from.
    """
    port: str
    innerNode: str
    innerPort: str
    #: Declared for the canvas so the instance node can colour the handle.
    #: Never consulted by expansion — the inner node's own port definition
    #: is what validation type-checks against.
    data_type: str = ""


class SubgraphInterfaceData(BaseModel):
    """The boundary of a subgraph: what an instance node exposes."""
    inputs: list[SubgraphPortData] = []
    outputs: list[SubgraphPortData] = []
    #: Inner node ids an incoming TRIGGER edge fans out to. Collapse records
    #: exactly the inner nodes that were triggered before it ran, so the
    #: expanded graph has the same entry points as the original. Empty means
    #: "fan out to the inner roots" (see ``expand_subgraphs``).
    triggerTargets: list[str] = []


class SubgraphDefinition(BaseModel):
    """A reusable block of graph, referenced by ``subgraph:<id>`` nodes.

    Local to one graph file (v1): definitions travel in the graph's own
    ``subgraphs`` list rather than a server-side registry, so a graph is
    still one portable artifact. Every instance node with the same ``id``
    shares this one definition -- editing it changes all of them.
    """
    id: str
    name: str = ""
    description: str = ""
    nodes: list[NodeData] = []
    edges: list[EdgeData] = []
    interface: SubgraphInterfaceData = Field(
        default_factory=SubgraphInterfaceData
    )


class GraphSettings(BaseModel):
    """Per-graph settings that belong to the saved graph (git-tracked)."""

    #: The device this graph runs on: ``cpu``, ``auto``, ``cuda``,
    #: ``cuda:N``, ``mps`` or ``mps:N``. ``None`` means the graph has no
    #: assignment and the run falls back to the submitter's device.
    device: str | None = None

    #: The seed this graph's runs and exports use. ``None`` means none.
    #: Bounded to the range the run path enforces, and strict: ``"7"``,
    #: ``true`` or ``2.0`` is refused rather than coerced, so a seed the
    #: server writes into a file is one the canvas reads the same way.
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED, strict=True)

    @field_validator("device")
    @classmethod
    def _device(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip().lower()
        if not v:
            return None
        if DEVICE_PATTERN.match(v) is None:
            raise ValueError(
                f"unknown device {v!r}; expected cpu, auto, cuda, cuda:N, "
                "mps or mps:N")
        return v


class GraphData(BaseModel):
    nodes: list[NodeData]
    edges: list[EdgeData]
    name: str = "Untitled"
    description: str = ""
    presets: list[PresetDefinition] = []
    # Persisted so the Teaching Inspector's segment overlays survive a
    # save/load round-trip. Optional; older graph files simply omit it.
    segmentGroups: list[SegmentGroupData] = []
    # Subgraph definitions (core#137). Optional; older graph files omit it.
    subgraphs: list[SubgraphDefinition] = []
    # The graph's own settings, its device and its seed. Optional; older
    # graph files simply omit it, and ``/save`` writes it only when one of
    # them is set.
    settings: GraphSettings | None = None


class GraphSaveRequest(GraphData):
    """A graph plus the ADDRESS ``POST /save`` should write it to.

    ``file`` is deliberately NOT on :class:`GraphData`, for the same reason
    :class:`GraphExportRequest` keeps the RUN's ``seed`` off it (the graph's
    own seed is ``settings.seed``): a ``GraphData``'s ``model_dump()`` IS the
    saved document (``app.core.project.split_graph`` takes exactly that
    dict), so a field living there is a field that ends up in graph files
    unless every writer remembers to strip it. Putting
    the address on the REQUEST is the whole point of this change -- a graph
    file must not have an opinion about where it is stored.
    """

    #: Where to write, before sanitization: the route turns it into
    #: ``<GRAPHS_DIR>/<file>.json`` (plus the ``.graph.json``/``.layout.json``
    #: pair in project mode), while ``name`` is left to be nothing but the
    #: graph's title.
    #:
    #: ``None`` (the default, i.e. an omitted field) is exactly what ``/save``
    #: did before this field existed -- the address is derived from ``name``.
    #: An older client, or a hand-rolled ``curl``, therefore keeps writing the
    #: same path it always wrote. An empty string is read the same way, since
    #: that is how a client usually spells "no file yet".
    file: str | None = None

    #: "Yes, replace whatever is at that address." Only consulted when the
    #: request named no ``file``, because only then did the SERVER choose the
    #: address -- by sanitizing ``name``, under a rule no client can reproduce
    #: (issue #455: a title ending in U+2EBF0 is a letter to Node's Unicode 17
    #: tables and an underscore to CPython's Unicode 14 ones, so an editor
    #: that pre-checked for a collision itself checked the wrong stem and
    #: overwrote a graph without asking). Such a request gets a 409 naming the
    #: occupant instead of a write; the client confirms with the user and
    #: re-posts with this set.
    #:
    #: THREE STATES, NOT TWO, and the third one is the whole reason this is
    #: ``bool | None``:
    #:
    #: * ``True``  -- the user was asked and said yes. Write.
    #: * ``False`` -- the sender KNOWS about the guard and has not been given a
    #:   yes yet. Refuse an occupied address with the 409, so the sender can
    #:   ask. The editor's first attempt sends exactly this.
    #: * ``None`` (the field omitted) -- the sender has never heard of the
    #:   guard, so there is nobody on the other end to ask and a 409 is not a
    #:   question, it is a save that failed. Write, exactly as ``/save`` did
    #:   before this field existed.
    #:
    #: A plain ``bool = False`` collapses the last two, and that is a live
    #: break rather than a theoretical one: ``file`` only shipped in 2.8.1, so
    #: EVERY dist up to 2.8.0 posts ``{name, nodes, edges}`` for an ordinary
    #: in-place Ctrl+S -- no address, no ``overwrite`` -- and the stem is
    #: occupied by definition, it is the graph being re-saved. Those builds
    #: would get a 409 they have no code path to answer (their ``saveGraph``
    #: raises on any non-2xx), so Save would simply stop working, and the same
    #: goes for every script written against the documented "the body is the
    #: graph, the address comes from ``name``" contract. The sentinel is what
    #: keeps "omitted" meaning what it has always meant.
    overwrite: bool | None = None


class GraphExportRequest(GraphData):
    """A graph plus the run settings an exported script has to carry.

    ``seed`` and ``deterministic`` are the RUN's settings and stay off
    :class:`GraphData`, whose dump is the saved document. The graph's own
    settings come with it: the export bakes ``settings.device`` in as
    ``GRAPH_DEVICE``, and ``settings.seed`` is the ``GRAPH_SEED`` default
    when the request carries no ``seed`` of its own.
    Both run settings are optional, so an older client (or a hand-rolled
    ``curl``) still exports, it just exports an unseeded script -- which is
    what every export did before core#136.
    """

    #: Canvas seed, baked in as the default for the generated ``--seed``.
    #: ``None`` falls back to the graph's ``settings.seed``, and to no seed
    #: when that is unset too.
    #:
    #: core#136 re-review, N-4. Bounded to the SAME range the run path
    #: enforces (``run_service._validate_options``). Without it a hand-rolled
    #: request could bake ``-1`` or ``2**86`` into ``GRAPH_SEED``, producing
    #: an export whose results the canvas would refuse to reproduce because
    #: it rejects that seed outright -- an export that disagrees with the
    #: graph it was exported from is worse than one that fails to build.
    #: Strict, like ``settings.seed``: ``"7"``, ``true`` or ``2.0`` is
    #: refused rather than coerced.
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED, strict=True)
    #: Canvas "deterministic kernels" toggle, default for
    #: ``--deterministic`` / ``--no-deterministic``.
    deterministic: bool = False


class ValidationIssueOut(BaseModel):
    """One finding of ``/validate``, beside its ``errors`` line.

    ``message`` is that line. ``code`` names the check, None for a check
    that has no code yet; ``node_id`` is the node the finding is about (a
    canvas id, or ``<block>/<inner>`` / ``<card>__<inner>`` for a node
    inside one), and ``params`` the values its sentence names -- what a
    client needs to say it in its own words. See
    ``app.core.validation_issues``.
    """

    message: str
    code: str | None = None
    node_id: str | None = None
    params: dict[str, Any] = {}


class GraphValidationResponse(BaseModel):
    valid: bool
    errors: list[str] = []
    #: One ValidationIssueOut per ``errors`` line, in the same order.
    issues: list[ValidationIssueOut] = []
    #: Findings that do not stop a run, such as one model trained by two
    #: nodes (#696). ``valid`` does not depend on them.
    warnings: list[ValidationIssueOut] = []


class NodeExecutionStatus(BaseModel):
    node_id: str
    status: str  # running | completed | error
    data: dict[str, Any] | None = None


# ── Graph-as-a-function schemas ─────────────────────────────────


class RunError(BaseModel):
    code: str
    message: str
    node_id: str | None = None
    details: list[Any] | None = None


class RunTiming(BaseModel):
    total_s: float


class RunEnvelope(BaseModel):
    """Response envelope for POST /api/graph/run/{name} AND
    POST /api/apps/{slug}/invoke.

    Every key is ALWAYS present (null when not applicable); HTTP status
    mirrors ``status``/``error.code``. ``app``/``version`` identify the
    published app and executed version on the invoke route; on the editor
    route both are always null. On invoke, ``graph`` and ``app`` are the
    slug on EVERY outcome, and ``version`` is null on errors before an
    app version was resolved. Forward compatibility (also stated on the
    docs page): clients MUST ignore unknown envelope fields, and
    ``error.code`` is an open enum — treat unknown codes as generic
    errors. The ``job`` key is reserved by name for the future async mode.
    """

    status: Literal["ok", "error"]
    run_id: str
    graph: str
    app: str | None = None
    version: int | None = None
    device: str | None = None
    outputs: dict[str, Any] | None = None
    error: RunError | None = None
    timing: RunTiming | None = None


class ContractInputSchema(BaseModel):
    name: str
    type: str
    required: bool
    default: Any = None
    description: str = ""


class ContractOutputSchema(BaseModel):
    name: str
    type: str = "ANY"
    description: str = ""


class GraphContractResponse(BaseModel):
    graph: str
    inputs: list[ContractInputSchema]
    outputs: list[ContractOutputSchema]
    problems: list[str] = []


# ── Preset schemas ──────────────────────────────────────────────

class InternalNodeSchema(BaseModel):
    id: str
    type: str
    params: dict[str, Any] = {}


class InternalEdgeSchema(BaseModel):
    source: str
    sourceHandle: str
    target: str
    targetHandle: str


class ExposedPortSchema(BaseModel):
    name: str
    internal_node: str
    internal_port: str
    data_type: str = ""
    description: str = ""


class ExposedParamSchema(BaseModel):
    internal_node: str
    param_name: str
    display_name: str
    group: str = ""
    param_def: ParamDefinitionSchema | None = None


# Do not add a field without a default here or in a schema it nests, nor
# tighten one, without reading tests/test_preset_definition_schema.py: a
# graph's own preset entry that stops parsing has every value of its cards
# blanked by the startup sweep across all stored runs (#541).
class PresetDefinition(BaseModel):
    preset_name: str
    # The defaults are the ones the installed registry has always given a
    # preset file that leaves the field out. Kept here, the one place both
    # kinds of definition are parsed, so a graph's own presets[] entry reads
    # exactly like that file (#541); PresetRegistry builds through them too.
    category: str = "Preset"
    description: str = ""
    tags: list[str] = []
    nodes: list[InternalNodeSchema]
    edges: list[InternalEdgeSchema]
    exposed_inputs: list[ExposedPortSchema] = []
    exposed_outputs: list[ExposedPortSchema] = []
    exposed_params: list[ExposedParamSchema] = []


class CreatePresetRequest(BaseModel):
    name: str
    description: str = ""
    category: str = "Custom"
    tags: list[str] = []
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    # The graph's own preset definitions, which a card on the canvas is
    # copied in from ahead of an installed one, as a run of it expands it
    # (#618). Dicts, not ``PresetDefinition``: an entry that does not parse
    # reaches ``build_preset_fallback`` and is refused by the card's name.
    presets: list[dict[str, Any]] = []


# Rebuild models that use forward references
GraphData.model_rebuild()
