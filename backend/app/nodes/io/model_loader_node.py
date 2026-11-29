import logging
import re
from typing import TYPE_CHECKING, Any

from ...core.advisories import emit_advisory
from ...core.device_utils import DEVICE_PARAM_DESCRIPTION, DEVICE_PARAM_OPTIONS
from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition

if TYPE_CHECKING:
    # `pathlib` is imported lazily inside the methods below (startup cost);
    # this makes the "Path" annotations resolvable to a type checker without
    # paying that cost at import time.
    from pathlib import Path

logger = logging.getLogger(__name__)

#: Cache for :func:`torch_nn_layer_globals`. The walk is cheap but not free,
#: and its answer cannot change while the interpreter is running.
_LAYER_GLOBALS: list[type] | None = None

#: Cache for :func:`codefyui_module_globals`, for the same reason.
_CODEFYUI_GLOBALS: list[type] | None = None

#: Cache for :func:`torch_function_globals`, for the same reason.
_FUNCTION_GLOBALS: list[Any] | None = None

#: How torch names the class its restricted unpickler stopped on.
_UNSUPPORTED_GLOBAL = re.compile(r"Unsupported global: GLOBAL ([\w.]+)")


def torch_nn_layer_globals() -> list[type]:
    """Every ``nn.Module`` subclass that ``torch.nn`` itself defines.

    This is the allowlist that makes ``load_mode="full_model"`` possible at
    all (#222). ``torch.load(..., weights_only=True)`` restricts unpickling
    to tensors and a small set of primitives, and a full-model file is a
    pickled ``nn.Module`` -- so the two contradict each other and the mode
    failed for every input it was written to accept.
    ``torch.serialization.safe_globals`` widens the restricted unpickler to
    named classes without turning it off, which resolves the contradiction
    without giving up the guarantee: a payload that pickles ``os.system``
    is still refused, because ``os.system`` is not a torch layer.

    The standing objection to an allowlist is that it is a list somebody has
    to maintain. This one is DERIVED -- a walk over the loaded subclasses of
    ``nn.Module``, filtered to the ones torch defines -- so there is nothing
    written down to fall out of date, and it tracks whatever torch the user
    installed rather than whatever torch was current when this was written.

    Scope, deliberately: layer CLASSES, and only torch's own. Reconstructing
    one rebuilds a ``__dict__``; it does not call user code. The NAMESPACE
    ``torch.nn.functional`` is still not admitted and never will be by this
    walk -- ``handle_torch_function`` lives there and dispatches to an
    arbitrary object's ``__torch_function__``. The two activation functions
    torch's own transformer layers store as attributes are admitted by exact
    identity instead; see :data:`_TORCH_FUNCTION_NAMES`.

    This is one of the three parts of the allowlist. CodefyUI's own module
    classes are the second and cannot be derived the same way -- see
    :func:`codefyui_module_globals`; the two torch functions are the third.
    :func:`full_model_safe_globals` joins them, and is what the loader and
    ``ModelSaver``'s save-time note both read.
    """
    global _LAYER_GLOBALS
    if _LAYER_GLOBALS is not None:
        return _LAYER_GLOBALS

    import torch.nn as nn

    # ``import torch`` already imports every ``torch.nn.modules`` submodule,
    # so the walk sees classes the top-level namespace does not re-export --
    # ``MultiheadAttention``'s ``out_proj`` is a
    # ``NonDynamicallyQuantizableLinear``, reachable only as
    # ``torch.nn.modules.linear.NonDynamicallyQuantizableLinear``.
    allowed: dict[str, type] = {"torch.nn.modules.module.Module": nn.Module}
    pending: list[type] = [nn.Module]
    seen: set[type] = set()
    while pending:
        for subclass in pending.pop().__subclasses__():
            if subclass in seen:
                continue
            seen.add(subclass)
            pending.append(subclass)
            # Keyed on where the class says it is DEFINED, not on what it is
            # called: a plugin's ``MyPack.Linear`` is not torch's, and a
            # subclass of a torch layer defined anywhere else is somebody
            # else's code. ``__module__`` is self-reported and writable, so
            # this is not a boundary against code already running in the
            # process -- which needs no pickle to do anything. It is a
            # boundary against the FILE, which is the thing being read.
            if getattr(subclass, "__module__", "").startswith("torch.nn."):
                allowed[f"{subclass.__module__}.{subclass.__qualname__}"] = subclass

    _LAYER_GLOBALS = list(allowed.values())
    return _LAYER_GLOBALS


# ── The curated half of the allowlist (#288) ─────────────────────────────
#
# #288's decision: a ``full_model`` file CodefyUI wrote has to load back into
# CodefyUI. Until it, the two halves of the round trip did not meet. #222 made
# the loader accept ``torch.nn``'s own classes and nothing else; #283 made
# CodefyUI's own module classes saveable. The product therefore wrote a file it
# then refused, and #287 could only paper over that with a save-time advisory.
#
# What makes widening affordable rather than reckless is WHERE this runs.
# "CodefyUI is a desktop tool that happens to speak HTTP" (docs/usage/
# shared-instances.md), deployed on localhost or behind a proxy on an intranet
# (docs/usage/deployment.md) -- there is no public upload endpoint, and the
# files an instance is asked to open are overwhelmingly the ones this install,
# or a colleague's install, wrote. That is an argument for widening the gate by
# one carefully chosen set of NAMES. It is not an argument for opening it:
# ``weights_only=True`` stays on, and #222's detonating payload still detonates
# nothing, because ``os.system`` is not on this list either.
#
# THE ADMISSION RULE, which is the whole safety argument. It has TWO halves,
# and an earlier draft of this comment stated only the first -- corrected in
# review of #288, because a future auditor following the wrong rule would admit
# the wrong class.
#
#   1. Reconstruction must only restore attributes. No ``__reduce__``, no
#      ``__setstate__``, no ``__getnewargs__`` -- nothing that turns restoring
#      an attribute into running something.
#
#   2. The CONSTRUCTOR must be safe to run with arbitrary, file-chosen
#      arguments. Read torch's ``_weights_only_unpickler``: the REDUCE opcode
#      does ``result = func(*args)`` for anything in the user-allowed globals
#      (torch 2.11, ``_weights_only_unpickler.py`` around :415). So admitting a
#      class does NOT only admit ``cls.__new__(cls)`` plus a ``__dict__``
#      update -- a crafted file can call ``cls(...)`` with values it chose.
#      Admissible therefore means: no filesystem, network or process side
#      effects, no mutation of global state (``torch.manual_seed`` and friends
#      -- a local ``torch.Generator`` is fine, which is what the seeded
#      constructors here use), no dynamic code (``eval`` / ``exec`` /
#      ``__import__``). Bad arguments raising, or allocating a large tensor,
#      is acceptable: that is a failed load, not a compromised one.
#
# Note that half 2 was ALREADY true of the torch half of the allowlist (#222) --
# admitting ``nn.Linear`` admits ``nn.Linear(...)`` on file-chosen sizes. It is
# not something #288 introduced; it is something #288's comment has to state,
# because this is now a list a human maintains.
#
# Every class below was audited against both halves, with the result recorded
# next to it. ``test_every_admitted_class_is_safe_to_reconstruct`` re-derives
# what is mechanically checkable -- the absence of pickle hooks, and the
# absence of the dangerous-call list from each class's constructor and the
# module-level helpers it reaches -- so a future edit that adds a
# ``__setstate__``, or an ``open()`` to one of these constructors, fails rather
# than quietly turning a name on this list into a code path. The part no test
# can prove (that running the constructor on nonsense arguments is merely
# useless) was hand-audited on 2026-08-12.
#
# EXACT IDENTITIES, never a module prefix. ``app.custom_nodes.*`` is code the
# user uploaded and ``cdui_plugins.*`` is code they installed; neither has been
# through review, both are deliberately outside this list, and an ``app.``
# prefix filter -- the obvious shortcut -- would have admitted the first of
# them. What is listed is what is admitted.
#
# Recorded as NAMES rather than imported at module scope, for two reasons. The
# node registry imports this module to read its metadata, and importing the
# LLM / VLA / diffusion node modules from here would drag ``torch`` onto that
# path -- the lazy-import property #283 went out of its way to preserve.
# Second, resolving at call time makes the answer independent of import ORDER:
# the torch half is a walk over LOADED subclasses, and deriving this half the
# same way would admit or refuse the same file depending on which nodes the
# session happened to have touched.
#
# The list is enumerated from the SAVE side: every ``nn.Module`` subclass
# ``app.nodes`` defines, because any of them can reach ``ModelSaver`` -- as the
# model itself, as a submodule of one, or (for the two loss modules) through an
# ANY-typed hop, which ``type_system`` allows into a MODEL port.
# ``test_the_allowlist_covers_every_codefyui_module_class`` fails when a new
# one is added and not audited, so this cannot rot quietly into the trap #288
# was opened about.
_CODEFYUI_MODULE_CLASSES: tuple[tuple[str, str], ...] = (
    # What every layer-editor model IS, and so #288's headline case. Audited:
    # holds an ``nn.ModuleDict`` of layers plus the plain dicts / lists /
    # tuples / strings describing the DAG. No pickle hooks.
    ("app.nodes.utility.graph_model", "GraphModelModule"),

    # The wrappers #283 hoisted out of a function into module scope (RNNBlock
    # joined them later for the I4 recurrent comparison).
    # Audited, all of them: each holds one torch submodule and/or the ints and
    # strings it was constructed from. No pickle hooks.
    ("app.nodes.utility.sequential_modules", "Reshape"),
    ("app.nodes.utility.sequential_modules", "SelectIndex"),
    ("app.nodes.utility.sequential_modules", "TransformerEncoderBlock"),
    ("app.nodes.utility.sequential_modules", "TransformerDecoderBlock"),
    ("app.nodes.utility.sequential_modules", "LSTMBlock"),
    ("app.nodes.utility.sequential_modules", "GRUBlock"),
    ("app.nodes.utility.sequential_modules", "RNNBlock"),
    ("app.nodes.utility.sequential_modules", "MultiHeadAttentionBlock"),
    ("app.nodes.utility.sequential_modules", "PositionalEncodingBlock"),

    # ``nn.RMSNorm`` for a torch older than 2.4, which ``make_rms_norm`` builds
    # in its place -- on such a torch every layer-editor model with an RMSNorm
    # layer holds one. Audited: the class defines no pickle hooks of its own
    # and inherits ``nn.Module.__setstate__``, which restores the instance
    # ``__dict__`` as the file has it. So a file can give any attribute any
    # value the weights_only unpickler admits (primitives, containers,
    # tensors, the classes on this list), not only the ``normalized_shape``,
    # ``eps`` and ``weight`` the constructor sets. ``forward`` only reads
    # ``normalized_shape``, ``eps`` and ``weight``; a malformed value makes it
    # raise (the shape check runs first) and runs no file-chosen code.
    ("app.nodes.utility.sequential_modules", "RMSNormFallback"),

    # The LLM wave's model (#289) and the three classes it is built from --
    # admitting the outer class alone would refuse the file one level down.
    # Audited: ints, floats, strings, bools, torch submodules, parameters and
    # buffers. No pickle hooks.
    ("app.nodes.llm.causal_lm_model_node", "CausalLMModule"),
    ("app.nodes.llm.causal_lm_model_node", "_DecoderBlock"),
    ("app.nodes.llm.causal_lm_model_node", "_CausalSelfAttention"),
    ("app.nodes.llm.causal_lm_model_node", "_FeedForward"),

    # The VLA policy and its two block types. Audited: ints, floats, strings,
    # torch submodules and parameters. No pickle hooks.
    ("app.nodes.vla.vla_model_node", "VLAModule"),
    ("app.nodes.vla.vla_model_node", "_EncoderBlock"),
    ("app.nodes.vla.vla_model_node", "_ExpertBlock"),

    # The diffusion U-Net and the two modules it composes. Audited: ints and
    # torch submodules. Their ``__init__`` seeds weights, and the unpickler CAN
    # reach it (rule 2 above), so that was checked rather than assumed: each
    # seeds a LOCAL ``torch.Generator`` and never ``torch.manual_seed``, so a
    # file-chosen seed changes only the tensor it then overwrites. No pickle
    # hooks.
    ("app.nodes.diffusion.diffusion_unet_node", "_DiffusionUNetModule"),
    ("app.nodes.diffusion._resblock_module", "_ResBlockModule"),
    ("app.nodes.diffusion.timestep_embedding_node", "_TimestepMLP"),

    # Transformer MoE, the seeded RNN cell, the RLHF reward head. Audited: ints
    # and torch submodules only; ``_SeededRNNCell``'s constructor is reachable
    # with a file-chosen seed and uses a local ``torch.Generator`` (the
    # ``torch.manual_seed`` calls in these two modules are in the NODES, which
    # the unpickler cannot reach). No pickle hooks.
    ("app.nodes.transformer.moe_layer_node", "_MoELayer"),
    ("app.nodes.transformer.moe_layer_node", "_ExpertFFN"),
    ("app.nodes.rnn.rnn_cell_node", "_SeededRNNCell"),
    ("app.nodes.rl.reward_model_node", "_RewardHead"),

    # The two loss modules. They travel on LOSS_FN ports rather than MODEL
    # ones, so they reach a save only through an ANY-typed hop -- listed
    # because that path exists, not because it is the usual one. Audited:
    # ints, floats and strings. No pickle hooks.
    ("app.nodes.llm.lm_cross_entropy_loss_node", "LMCrossEntropyLoss"),
    ("app.nodes.vla.vla_model_node", "VLABehaviorLoss"),
)


def codefyui_module_globals() -> list[type]:
    """The classes in :data:`_CODEFYUI_MODULE_CLASSES`, resolved and cached.

    The curated half of the ``full_model`` allowlist (#288). See the comment
    above the data for the decision, the threat model, the admission rule and
    the per-class audit.
    """
    global _CODEFYUI_GLOBALS
    if _CODEFYUI_GLOBALS is not None:
        return _CODEFYUI_GLOBALS

    from importlib import import_module

    resolved: list[type] = []
    for module_path, qualname in _CODEFYUI_MODULE_CLASSES:
        obj: Any = import_module(module_path)
        for part in qualname.split("."):
            obj = getattr(obj, part, None)
        if not isinstance(obj, type):
            # A rename that did not update the list. Raised rather than
            # skipped: skipping would un-admit a class silently, and the
            # symptom -- a file that used to load and now does not -- would
            # appear a release later with nothing pointing here.
            raise RuntimeError(
                f"The full_model allowlist names {module_path}.{qualname}, "
                f"which is no longer a class there. It was renamed, moved or "
                f"removed; update _CODEFYUI_MODULE_CLASSES in "
                f"app/nodes/io/model_loader_node.py to match (#288)."
            )
        resolved.append(obj)

    _CODEFYUI_GLOBALS = resolved
    return _CODEFYUI_GLOBALS


# ── The function part of the allowlist (#288 follow-up, 2026-08-12) ──────
#
# #334 shipped the two class parts above and left the function question open,
# with the cost recorded as two strict xfails: ``nn.TransformerEncoderLayer``
# and ``nn.TransformerDecoderLayer`` store their activation CALLABLE as a plain
# attribute, so every transformer checkpoint saved fine and was refused on the
# way back in -- the exact trap #288 was opened about, one category over from
# the one #334 closed.
#
# THE MAINTAINER'S RULING, 2026-08-12: torch-owned activation functions are
# admitted BY EXACT IDENTITY, because a pure tensor function invoked with
# arbitrary file-chosen arguments has strictly LESS surface than the
# already-admitted classes' constructors -- which the REDUCE path can also
# invoke, as the rule above ``_CODEFYUI_MODULE_CLASSES`` spells out. Admitting
# ``nn.Linear`` already admits ``nn.Linear(*file_chosen_args)``; admitting
# ``F.relu`` admits ``F.relu(*file_chosen_args)``, which returns a tensor or
# raises. The function case is the smaller of the two, and #334 admitted the
# larger one first. That was inconsistent, not cautious.
#
# THE AUDIT CRITERION FOR A FUNCTION -- four parts, all four required:
#
#   1. torch-owned. ``__module__`` starts with ``torch.``. Self-reported and
#      writable, so this is a boundary against the FILE (which chooses a NAME
#      the unpickler resolves), not against code already in the process.
#   2. A pure tensor operation: tensors in, a tensor out.
#   3. No filesystem, network or process side effects.
#   4. No global-state mutation, and safe under ARBITRARY arguments -- raising,
#      or allocating something large, is a failed load rather than a
#      compromised one.
#
# EXACT IDENTITIES, NEVER A NAMESPACE, and that is the whole of the difference
# between this and the widening #222 refused. ``torch.nn.functional`` as a
# PREFIX would admit ``handle_torch_function``, which dispatches to an
# arbitrary object's ``__torch_function__`` and so is a general-purpose call
# gadget; it would also admit whatever torch adds to that namespace next,
# unaudited. Two names are admitted. Everything else there is still refused,
# and ``test_the_function_allowlist_is_exact_not_a_namespace`` proves it with a
# sibling function from the same module.
#
# ENUMERATED FROM THE SAVE SIDE, like the class list above: a sweep over every
# layer ``_build_layer`` builds, every CodefyUI module family, and the
# layer-editor graph model, collecting function-valued instance attributes. The
# sweep finds exactly one -- ``TransformerEncoderLayer.activation`` /
# ``TransformerDecoderLayer.activation`` holding ``F.relu``, because no CodefyUI
# node exposes an activation choice and torch's default is ``relu``.
# ``F.gelu`` is admitted alongside it because, for a layer constructed the way
# torch's API documents -- ``activation`` as a STRING -- it is the only other
# value that attribute can hold: ``_get_activation_fn`` maps the string to
# ``F.relu`` or ``F.gelu`` and raises on anything else. So over
# string-constructed layers, enumerating the attribute's possible VALUES is
# complete in a way that enumerating today's node params is not -- a hand-built
# or future gelu-activated layer would otherwise reopen the same gap for the
# same reason.
#
# That completeness is scoped, and the scope matters to the next reader.
# ``nn.TransformerEncoderLayer(..., activation=torch.tanh)`` bypasses
# ``_get_activation_fn`` entirely and stores the callable verbatim, so the
# attribute CAN hold an arbitrary function -- which is exactly why
# ``ModelSaver``'s function walk is live code and not a formality. Such a layer
# gets the save-time warning naming what it stored, and the load refuses it by
# name. Two admitted identities, not "the activation slot is now safe".
# ``test_the_admitted_functions_are_what_the_save_side_stores`` re-runs the
# sweep, so a layer that starts storing a third function by DEFAULT fails here
# rather than rotting into a refusal a release later.
#
# One correction to the ruling's wording, found by running the sweep rather
# than assuming: ``F.gelu`` is NOT a plain Python function. It is
# ``torch._C._nn.gelu``, a C binding of a single ATen op, and that is what
# pickle writes down for it. That is LESS surface than ``F.relu`` (which has a
# Python body that can dispatch), not more -- so it is admitted, and the audit
# test asserts "a function or a builtin function, and never a type" rather
# than the stricter "plain function" the ruling described.
#
# Recorded as NAMES for the same two reasons the class list is: keeping
# ``torch`` off the node registry's import path, and making the answer
# independent of import order.
_TORCH_FUNCTION_NAMES: tuple[tuple[str, str], ...] = (
    # What ``nn.TransformerEncoderLayer(...)`` and ``...DecoderLayer(...)``
    # store as ``self.activation`` for the default ``activation="relu"``,
    # whatever spelling they were constructed with -- and so what every
    # CodefyUI transformer block, and every layer-editor graph containing one,
    # has hanging off it. Audited: elementwise ``max(x, 0)``. Pure, no side
    # effects, no global state; a hostile argument raises.
    ("torch.nn.functional", "relu"),

    # The other value ``_get_activation_fn`` can return for a string-constructed
    # layer. Audited: elementwise arithmetic, no side effects, no global state.
    #
    # On the module written here. It is NOT load-bearing for admission, and an
    # earlier draft of this comment claimed it was: ``F.gelu`` and
    # ``torch._C._nn.gelu`` are ONE object, and ``safe_globals`` keys on the
    # resolved object's own ``__module__``/``__qualname__``
    # (``_weights_only_unpickler._get_user_allowed_globals``), so this tuple's
    # module string is only an IMPORT PATH -- spelling it
    # ``("torch.nn.functional", "gelu")`` resolves to the same object and admits
    # the same name, which a reviewer confirmed by mutating it.
    #
    # It is still the better spelling, for a different reason: it pins
    # resolution to the exact C op that was audited. Should torch ever add a
    # public Python ``F.gelu`` WRAPPER, ``torch.nn.functional.gelu`` would
    # quietly resolve to a different, unaudited object and admit it; this path
    # either keeps resolving to the audited op or fails loudly through the
    # resolver's guard below. That guard is also the answer to "``torch._C._nn``
    # is private": if torch moves or renames it, the failure is a RuntimeError
    # naming this entry, not a silently un-admitted checkpoint.
    ("torch._C._nn", "gelu"),
)


def torch_function_globals() -> list[Any]:
    """The functions in :data:`_TORCH_FUNCTION_NAMES`, resolved and cached.

    The third part of the ``full_model`` allowlist. See the comment above the
    data for the 2026-08-12 maintainer decision, its rationale, the four-part
    function audit criterion, and the save-side enumeration it came from.
    """
    global _FUNCTION_GLOBALS
    if _FUNCTION_GLOBALS is not None:
        return _FUNCTION_GLOBALS

    from importlib import import_module

    resolved: list[Any] = []
    for module_path, qualname in _TORCH_FUNCTION_NAMES:
        obj: Any = import_module(module_path)
        for part in qualname.split("."):
            obj = getattr(obj, part, None)
        if not callable(obj) or isinstance(obj, type):
            # Raised rather than skipped, for the same reason the class
            # resolver raises: skipping would silently un-admit a name, and the
            # symptom -- a transformer checkpoint that used to load and now
            # does not -- would surface a release later with nothing pointing
            # here.
            raise RuntimeError(
                f"The full_model allowlist names {module_path}.{qualname}, "
                f"which is no longer a function there. Torch moved, renamed or "
                f"removed it; update _TORCH_FUNCTION_NAMES in "
                f"app/nodes/io/model_loader_node.py to match (#288)."
            )
        resolved.append(obj)

    _FUNCTION_GLOBALS = resolved
    return _FUNCTION_GLOBALS


def full_model_safe_globals() -> list[Any]:
    """Every class and function ``load_mode="full_model"`` will reconstruct.

    The derived torch class part, the curated CodefyUI class part and the two
    torch activation functions, in ONE place, read by both ends of the round
    trip: this node's loader and ``ModelSaver``'s save-time note. The note
    being derived from the same call is what stops it drifting from what the
    loader actually accepts -- which was the whole reason #287 could describe
    the gap correctly while it existed, and what made the note's wording change
    a consequence of this widening rather than a second edit that could
    disagree with it.
    """
    return [
        *torch_nn_layer_globals(),
        *codefyui_module_globals(),
        *torch_function_globals(),
    ]


def _full_model_refusal(p: "Path", exc: Exception) -> str:
    """The message a user gets when a full-model file will not load.

    The complaint in #222 was not only that the mode failed, it was that it
    failed unreadably: a legitimate-looking dropdown entry produced a raw
    unpickler traceback with no hint that a safe default was involved, what
    it stopped on, or what to do instead. All three go in the message,
    because the engine surfaces ``str(exception)`` and keeps the traceback
    only under DEBUG.
    """
    refused = _UNSUPPORTED_GLOBAL.search(str(exc))
    if refused is not None:
        detail = (
            f"it contains {refused.group(1)}, which is not one of the things "
            f"CodefyUI will reconstruct -- torch.nn's own layer classes, "
            f"CodefyUI's own module classes, and the two torch activation "
            f"functions those layers store (#288). A class from a custom node "
            f"or a plugin is not on that list, and neither is any other "
            f"function"
        )
    else:
        detail = f"{type(exc).__name__}: {exc}"

    return (
        f"full_model mode could not load {p.name}: {detail}.\n"
        "\n"
        "A full-model file is a pickle, so loading one runs whatever is in "
        "it. CodefyUI therefore reads it under torch's restricted unpickler "
        "(weights_only=True) and does not turn that off; the restriction is "
        "widened just far enough to rebuild models made of stock torch.nn "
        "layers and of CodefyUI's own layers -- plus, by exact name, the two "
        "activation functions torch's transformer layers store -- and "
        "everything else is refused rather than executed.\n"
        "\n"
        "Two ways forward:\n"
        "  1. Use a state_dict, which is the supported path and this node's "
        "default. Save with ModelSaver (save_mode=state_dict), then wire the "
        "architecture into this node's 'model' input and set "
        "load_mode=state_dict.\n"
        "  2. If you trust this file, convert it once outside CodefyUI:\n"
        "     torch.save(torch.load(PATH, weights_only=False).state_dict(), "
        "NEW_PATH)\n"
        "     and load NEW_PATH with load_mode=state_dict. Only do this for "
        "a file you produced or got from a source you trust -- that "
        "weights_only=False is the arbitrary-code-execution step, which is "
        "why it is not something CodefyUI will do for you."
    )


#: Prefix on the canvas-log line a key-mismatch advisory carries; the Log tab
#: has no severity of its own (see ``core.advisories``).
_LOG_PREFIX = "[WARN] ModelLoader: "

#: How many key names a message lists before it says "and N more".
_KEYS_SHOWN = 5


def _first_keys(keys: list[str]) -> str:
    shown = ", ".join(keys[:_KEYS_SHOWN])
    if len(keys) > _KEYS_SHOWN:
        shown += f", ... ({len(keys) - _KEYS_SHOWN} more)"
    return shown


def _prefix_hint(model_keys: list[str], file_keys: list[str]) -> str | None:
    """Name the one prefix that would make the two key sets line up.

    The usual cause of a zero-overlap load is a wrapper: the model names its
    weights ``net.0.weight`` and the file ``0.weight``, or the reverse (a
    ``module.`` prefix from ``DataParallel``). Returns ``None`` unless adding
    or removing a single prefix maps every key of the smaller side onto the
    other.
    """
    if not model_keys or not file_keys:
        return None
    for longer, shorter, verb in (
        (model_keys, file_keys, "added"),
        (file_keys, model_keys, "removed"),
    ):
        longer_set = set(longer)
        probe = shorter[0]
        for key in longer:
            if not key.endswith("." + probe):
                continue
            prefix = key[: len(key) - len(probe)]
            if all(prefix + k in longer_set for k in shorter):
                return (f"the file's names match the model's once the prefix "
                        f"'{prefix}' is {verb}")
    return None


def _refuse_zero_overlap(file_name: str, model_keys: list[str], file_keys: list[str]) -> None:
    """Raise when not one of the file's tensor names is one of the model's.

    Such a load changes nothing. Under ``strict=False`` torch reports it as a
    success, which is how a run trains from random weights while the user
    believes it fine-tunes; under ``strict=True`` torch's own message lists
    every name and never says why they differ. Checked BEFORE
    ``load_state_dict`` so the refused load leaves the model untouched.
    """
    if not model_keys or not file_keys or set(model_keys) & set(file_keys):
        return
    hint = _prefix_hint(model_keys, file_keys)
    if hint:
        cause = (f"Likely cause: {hint}, i.e. one side was saved from a "
                 f"wrapper around the other. Wire in the same network the "
                 f"weights were saved from, or re-save them from this one.")
    else:
        cause = ("The file was saved from a different architecture than the "
                 "one wired into 'model'. Wire in the architecture the weights "
                 "were saved from.")
    raise ValueError(
        f"ModelLoader would load 0 of {len(model_keys)} tensors from "
        f"{file_name}: none of the file's names match the model's. "
        f"Model expects: {_first_keys(model_keys)}. "
        f"File has: {_first_keys(file_keys)}. {cause}"
    )


def _key_mismatch_note(file_name: str, model_keys: list[str], file_keys: list[str],
                       missing: list[str], unexpected: list[str]) -> str | None:
    """Say what a ``strict=False`` load skipped, or ``None`` if nothing was."""
    if not missing and not unexpected:
        return None
    # Counted from the names, not as ``len(model_keys) - len(missing)``:
    # BatchNorm fills in its own ``num_batches_tracked`` when a file lacks it,
    # so ``missing`` undercounts by one per BatchNorm layer.
    loaded = len(set(model_keys) & set(file_keys))
    parts = [f"Loaded {loaded} of {len(model_keys)} tensors from {file_name} "
             f"(strict=False)."]
    if missing:
        parts.append(f"{len(missing)} model tensor(s) kept their current "
                     f"values because the file has no entry for them: "
                     f"{_first_keys(missing)}.")
    if unexpected:
        parts.append(f"{len(unexpected)} file entry(ies) were ignored because "
                     f"the model has no tensor of that name: "
                     f"{_first_keys(unexpected)}.")
    return " ".join(parts)


def _load_state_dict_file(p: "Path", load_device: Any) -> Any:
    """``torch.load`` a weights file, naming a full-model file for what it is.

    A full-model file is a pickled ``nn.Module``; the plain restricted
    unpickler refuses its classes with torch's generic "Weights only load
    failed" text, which says nothing about the load_mode switch that fixes it.
    """
    import pickle

    import torch

    try:
        return torch.load(str(p), map_location=load_device, weights_only=True)
    except pickle.UnpicklingError as exc:
        refused = _UNSUPPORTED_GLOBAL.search(str(exc))
        what = f" (it contains {refused.group(1)})" if refused else ""
        raise ValueError(
            f"ModelLoader (load_mode=state_dict) could not read {p.name} as a "
            f"state_dict{what}. This looks like a full_model file, a whole "
            f"pickled model saved with ModelSaver save_mode=full_model. Set "
            f"load_mode=full_model to load it, or re-save it with "
            f"save_mode=state_dict."
        ) from exc


def _not_a_module_message(file_name: str, loaded: Any) -> str:
    """The error for a full_model load whose file holds no model."""
    if isinstance(loaded, dict):
        if isinstance(loaded.get("model_state_dict"), dict):
            kind = "a CheckpointSaver checkpoint (weights plus optimizer state)"
        else:
            kind = "a state_dict (tensors by name, without the architecture)"
        return (
            f"ModelLoader (load_mode=full_model) read {file_name}, but it holds "
            f"{kind}, which is not a model. Set load_mode=state_dict and wire "
            f"the architecture (for example a SequentialModel) into the "
            f"'model' input."
        )
    return (
        f"ModelLoader (load_mode=full_model) read {file_name}, but it holds a "
        f"{type(loaded).__name__}, which is not a model. Pick a file saved "
        f"with ModelSaver save_mode=full_model, or use load_mode=state_dict."
    )


class ModelLoaderNode(BaseNode):
    NODE_NAME = "ModelLoader"
    CATEGORY = "IO"
    DESCRIPTION = "Load weights into a model, or a whole saved model"
    DETAILS = (
        "state_dict mode needs a model wired in and reads .pt, .pth or "
        ".safetensors. full_model mode rebuilds the saved module itself under "
        "torch's restricted unpickler, so it accepts stock torch.nn layers and "
        "CodefyUI's own layers and refuses everything else, including classes from "
        "custom nodes and plugins. A file whose tensor names match none of the "
        "model's is refused; with strict off, a partial load writes a run-log "
        "warning listing the tensors it skipped."
    )

    # #254. In ``state_dict`` mode this node's product is a MUTATION of the
    # model it was handed -- ``load_state_dict`` writes in place -- and a
    # cache hit returns the recorded outputs without calling execute(), so
    # the load simply does not happen. Measured on the realistic shape
    # (pretrained weights -> fine-tune), fed by a cacheable model source and
    # run three times against one ExecutionCache: 1 / 0 / 0 real execute()
    # calls, and TrainingLoop saw the file's weight only on run 1
    # (0.05 -> 0.085 -> 0.157) -- every later run silently continued from
    # where the last one stopped instead of restarting from the file.
    #
    # In ``full_model`` mode there is no input to mutate, but the module it
    # returns is a live handle that downstream training mutates in place;
    # replaying it hands run 2 run 1's already-trained network. That is
    # exactly the ``SequentialModel`` bug #253 fixed, one node over.
    #
    # This DOES undo the ``cacheable = True`` #144 gave it -- measured, and
    # smaller than it sounds. The engine refuses to cache a node with any
    # non-cacheable upstream, and ``state_dict`` mode's model comes from a
    # weight-owning node, every one of which is non-cacheable; on the
    # shipped shape it measured 1 / 1 / 1 execute() calls across three runs
    # BEFORE this change, i.e. the hit #144 re-enabled was already
    # unreachable there. #144's fingerprint mechanism is untouched and
    # still serves the reader nodes it was built for (Dataset, CSVReader,
    # ImageReader ...).
    cacheable = False

    @staticmethod
    def _resolve_path(path: str) -> "Path":
        from pathlib import Path

        from ...config import settings

        p = Path(path)
        if not p.is_absolute():
            p = settings.MODELS_DIR / p
        return p.resolve()

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(
                name="model",
                data_type=DataType.MODEL,
                description="Model architecture to load weights into (required for state_dict mode)",
                optional=True,
            ),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="model", data_type=DataType.MODEL, description="Model with loaded weights"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(
                name="path",
                param_type=ParamType.MODEL_FILE,
                default="",
                description="Path to the weights file (.pt, .pth, .safetensors)",
            ),
            ParamDefinition(
                name="load_mode",
                param_type=ParamType.SELECT,
                default="state_dict",
                description=(
                    "Load mode: state_dict (requires model input) or full_model. "
                    "full_model rebuilds the saved module itself and is read under "
                    "torch's restricted unpickler, so it accepts models made of "
                    "stock torch.nn layers and of CodefyUI's own layers, and "
                    "refuses anything else -- including classes from custom nodes "
                    "or plugins, and any function other than the two torch "
                    "activations its transformer layers store"
                ),
                options=["state_dict", "full_model"],
            ),
            ParamDefinition(
                name="device",
                param_type=ParamType.SELECT,
                default="auto",
                options=list(DEVICE_PARAM_OPTIONS),
                description=DEVICE_PARAM_DESCRIPTION,
                advanced=True,
            ),
            ParamDefinition(
                name="strict",
                param_type=ParamType.BOOL,
                default=True,
                description="Whether to strictly enforce that the keys in state_dict match (state_dict mode only)",
            ),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any], *, context: Any = None) -> dict[str, Any]:
        import torch

        from ...config import settings

        from ...core.device_utils import is_mps_device, resolve_node_device, to_device

        path = params.get("path", "")
        if not str(path or "").strip():
            # "" would resolve to MODELS_DIR itself and fail as a directory.
            raise ValueError(
                "ModelLoader has no file selected. Pick one from the `path` "
                "dropdown, or use the upload button next to it to add a "
                "weights file."
            )
        load_mode = params.get("load_mode", "state_dict")
        device = resolve_node_device(params.get("device"), context)
        strict = params.get("strict", True)

        # MPS can't receive float64 via map_location, so stage doubles on CPU
        # and let to_device downcast them on the way to the device.
        load_device = "cpu" if is_mps_device(device) else device

        p = self._resolve_path(path)

        # Restrict reads to project data directory
        data_root = settings.MODELS_DIR.parent.resolve()
        if not p.is_relative_to(data_root):
            raise ValueError("Weights file path must be within the project data directory")

        if not p.exists():
            raise FileNotFoundError(f"Weights file not found: {p}")

        is_safetensors = p.suffix == ".safetensors"
        log_line: str | None = None

        if load_mode == "state_dict":
            model = inputs.get("model")
            if model is None:
                raise ValueError(
                    "state_dict mode requires a model input. "
                    "Connect a SequentialModel or other model node, or use full_model mode."
                )
            if is_safetensors:
                from safetensors.torch import load_file
                state_dict = load_file(str(p), device=load_device)
            else:
                state_dict = _load_state_dict_file(p, load_device)
            if isinstance(state_dict, dict) and isinstance(
                    state_dict.get("model_state_dict"), dict):
                # A CheckpointSaver file wraps the weights next to the epoch
                # and the optimizer state; its model entry is what was meant
                # (#701).
                logger.info(
                    "%s is a CheckpointSaver checkpoint; loading its "
                    "model_state_dict", p.name)
                state_dict = state_dict["model_state_dict"]
            model_keys = list(model.state_dict().keys())
            file_keys = list(state_dict.keys())
            _refuse_zero_overlap(p.name, model_keys, file_keys)
            outcome = model.load_state_dict(state_dict, strict=strict)
            # strict=False never raises on a key mismatch, so the return value
            # is the only record of what was skipped; without this note a
            # partial load was indistinguishable from a complete one.
            note = _key_mismatch_note(
                p.name, model_keys, file_keys,
                list(outcome.missing_keys), list(outcome.unexpected_keys))
            if note is not None:
                log_line = emit_advisory(
                    note, kind="model_loader_key_mismatch", prefix=_LOG_PREFIX,
                    context=context, logger=logger)
            model = to_device(model, device)
            param_count = sum(p_.numel() for p_ in model.parameters())
            logger.info("Loaded state_dict from %s (%s parameters, strict=%s)", p, f"{param_count:,}", strict)
        else:
            if is_safetensors:
                raise ValueError("safetensors format only supports state_dict mode, not full_model")
            model = self._load_full_model(p, load_device)
            if not isinstance(model, torch.nn.Module):
                raise ValueError(_not_a_module_message(p.name, model))
            model = to_device(model, device)
            logger.info("Loaded full model from %s (%s)", p, type(model).__name__)

        result: dict[str, Any] = {"model": model}
        if log_line is not None:
            result["__log__"] = log_line
        return result

    @staticmethod
    def _load_full_model(p: "Path", load_device: Any) -> Any:
        """Unpickle a whole ``nn.Module``, without unpickling anything else.

        ``weights_only=True`` stays on. It is widened -- for this call only,
        which is what the context manager is for -- to the classes in
        :func:`full_model_safe_globals`, and to nothing else.
        """
        import torch

        # Built BEFORE the try: a stale entry in the curated list raises a
        # RuntimeError that says exactly which name to fix, and swallowing it
        # into the "could not load this file" message would blame the file for
        # a bug in this module.
        allowed = full_model_safe_globals()

        try:
            with torch.serialization.safe_globals(allowed):
                return torch.load(str(p), map_location=load_device, weights_only=True)
        except Exception as exc:
            raise ValueError(_full_model_refusal(p, exc)) from exc
