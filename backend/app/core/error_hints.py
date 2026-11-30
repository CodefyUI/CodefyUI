"""Plain-language hints for the node failures a beginner meets first.

The raw PyTorch message (``mat1 and mat2 shapes cannot be multiplied
(64x3136 and 1024x10)``) is accurate and names nothing the student typed.
This module maps a failure to a stable *hint id* plus a few values pulled
out of the message, and the editor turns that into "What this means" and
"What to try" in the student's language. The wording lives in the client's
locale files; only ids and numbers travel.

Rules, in order of importance:

* **Never guess.** An exception that matches no rule gets no hint (``None``).
  A wrong explanation is worse than none, because a beginner trusts it.
* **Pure.** No torch import, no I/O. The caller passes the exception, the
  failing node's type and params, and (when it has them) a short description
  of the node's inputs from :func:`describe_inputs`.
* **Additive.** The engine puts the result under ``hint`` on the node's error
  payload; a client that does not know the field ignores it, and a client
  that does not know an id shows nothing extra.

The patterns below are pinned by ``tests/test_error_hints.py``, which
produces each message by actually running the failing torch call, so a
change in PyTorch's wording fails a test instead of silently dropping hints.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

#: Every id this module can return. The frontend keeps the same list; an id
#: added here without copy there simply shows no explanation.
HINT_IDS = (
    "linear_in_features",
    "linear_needs_flatten",
    "matmul_shape",
    "conv_channels",
    "norm_features",
    "wrong_ndim",
    "size_mismatch",
    "concat_size_mismatch",
    "batch_size_mismatch",
    "reshape_invalid",
    "labels_not_long",
    "labels_extra_dim",
    "dtype_mismatch",
    "embedding_index_dtype",
    "target_out_of_range",
    "embedding_out_of_range",
    "device_mismatch",
    "out_of_memory",
    "loss_not_finite",
    "input_not_connected",
    "file_not_found",
    "missing_package",
    "missing_pack",
    "script_policy",
)

_MATMUL = re.compile(
    r"mat1 and mat2 shapes cannot be multiplied \((\d+)x(\d+) and (\d+)x(\d+)\)")
_CONV_CHANNELS = re.compile(
    r"expected input\[([^\]]*)\] to have (\d+) channels, but got (\d+) channels")
_NORM_FEATURES = re.compile(r"running_mean should contain (\d+) elements not (\d+)")
_NDIM = re.compile(
    r"Expected (\d+)D \(unbatched\) or (\d+)D \(batched\) input to (\w+), "
    r"but got input of size: \[([^\]]*)\]")
_SIZE = re.compile(
    r"The size of tensor a \((\d+)\) must match the size of tensor b \((\d+)\) "
    r"at non-singleton dimension (-?\d+)")
_CAT = re.compile(
    r"Sizes of tensors must match except in dimension (-?\d+)\. "
    r"Expected size (\d+) but got size (\d+)")
_BATCH = re.compile(
    r"Expected input batch_size \((\d+)\) to match target batch_size \((\d+)\)")
_RESHAPE = re.compile(r"shape '(\[[^\]]*\])' is invalid for input of size (\d+)")
_SCALAR = re.compile(r"expected scalar type (\w+) but found (\w+)")
#: torch 2.14 wording of the same cross-entropy failure: "expected target
#: dtype to be Long or Byte, but got Float".
_TARGET_DTYPE = re.compile(r"expected target dtype to be (\w+)(?: or \w+)*, but got (\w+)")
_SAME_DTYPE = re.compile(
    r"must have the same dtype, but got (\w+) and (\w+)")
_TYPE_PAIR = re.compile(r"Input type \(([^)]*)\) and (?:weight|bias) type \(([^)]*)\) should be the same")
_EMB_DTYPE = re.compile(r"'indices' to have one of the following scalar types: [^;]*; but got (\S+)")
_TARGET_RANGE = re.compile(r"Target (-?\d+) is out of bounds")
_DEVICES = re.compile(
    r"Expected all tensors to be on the same device, but (?:found at least two devices, )?"
    r"(?:got \w+ is on )?([\w:]+)(?:, different from other tensors on|,| and) ([\w:]+)")
_NOT_ON_DEVICE = re.compile(r"Tensor on device (\S+) is not on the expected device (\S+?)!")
_ARG_DEVICE = re.compile(r"Tensor for argument \w+ is on (\S+) but expected on (\S+)")
_PAIR_DEVICE = re.compile(
    r"input\(device='?([\w:]+)'?\) and weight\(device='?([\w:]+)'?\)\s+must be on the same device")
_LOSS_NAN = re.compile(r"\bloss\b[^\n]*\b(nan|inf|infinite|non-finite)\b", re.IGNORECASE)

#: Device spellings in torch's tensor type names, for the "Input type ...
#: and weight type ... should be the same" form of a device mismatch.
_TYPE_DEVICE = (("MPS", "mps"), ("cuda.", "cuda"), ("Cuda", "cuda"))


def describe_inputs(inputs: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Shape, dtype and device of each tensor input, by port. Never raises.

    Duck-typed on ``.shape``/``.dtype``/``.device`` so this module needs no
    torch import; non-tensor inputs (models, datasets, numbers) are left out.
    """
    out: dict[str, dict[str, Any]] = {}
    try:
        items = list(inputs.items())
    except Exception:  # noqa: BLE001 - a description is never worth an exception
        return out
    for port, value in items:
        try:
            shape = getattr(value, "shape", None)
            dtype = getattr(value, "dtype", None)
            if shape is None or dtype is None:
                continue
            entry: dict[str, Any] = {
                "shape": [int(s) for s in shape],
                "dtype": str(dtype).replace("torch.", ""),
            }
            device = getattr(value, "device", None)
            if device is not None:
                entry["device"] = str(device)
            out[str(port)] = entry
        except Exception:  # noqa: BLE001
            continue
    return out


#: Longest string a hint value may carry. A hint is an id and a few short
#: values the client drops into a sentence; a value pulled out of a message
#: (a file path, a shape) is shortened to its TAIL, which is the part that
#: names the file, so the hint can never be what makes an event large.
HINT_VALUE_MAX_CHARS = 200


def clip_hint_value(value: Any) -> Any:
    """*value* if it is a short scalar, a shortened string, or None."""
    if isinstance(value, bool) or isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        if len(value) > HINT_VALUE_MAX_CHARS:
            return "..." + value[-(HINT_VALUE_MAX_CHARS - 3):]
        return value
    return None


def _hint(hint_id: str, **values: Any) -> dict[str, Any]:
    clipped = {k: clip_hint_value(v) for k, v in values.items() if v is not None}
    return {"id": hint_id, "values": {k: v for k, v in clipped.items() if v is not None}}


def _type_device(name: str) -> str:
    for marker, device in _TYPE_DEVICE:
        if marker in name:
            return device
    return "cpu"


def _first_tensor(meta: Mapping[str, Mapping[str, Any]]) -> Mapping[str, Any] | None:
    if "tensor" in meta:
        return meta["tensor"]
    for entry in meta.values():
        return entry
    return None


def _is_linear(node_type: str) -> bool:
    return node_type == "Linear" or node_type.endswith("Linear")


def _computes_class_loss(node_type: str) -> bool:
    """A node whose failure "expected Long, found Float" is about LABELS.

    The bare message comes from any op that wants a whole-number tensor
    (``torch.bmm`` of a long and a float tensor says exactly the same), so
    it names labels only where a classification loss runs: a loss node or a
    training loop. Everywhere else it is a plain dtype mismatch.
    """
    return "Loss" in node_type or node_type.endswith(("TrainingLoop", "Train"))


def classify_error(
    exc: BaseException,
    *,
    node_type: str = "",
    params: Mapping[str, Any] | None = None,
    input_meta: Mapping[str, Mapping[str, Any]] | None = None,
    input_ports: list[str] | tuple[str, ...] | None = None,
    provided_inputs: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any] | None:
    """``{"id": ..., "values": {...}}`` for a failure we can explain, else None.

    Never raises: a classifier fault must not replace the error it was asked
    to explain.
    """
    try:
        return _classify(
            exc,
            node_type=node_type or "",
            params=params or {},
            meta=input_meta or {},
            input_ports=input_ports,
            provided=provided_inputs,
        )
    except Exception:  # noqa: BLE001
        return None


def _classify(
    exc: BaseException,
    *,
    node_type: str,
    params: Mapping[str, Any],
    meta: Mapping[str, Mapping[str, Any]],
    input_ports: list[str] | tuple[str, ...] | None,
    provided: list[str] | tuple[str, ...] | None,
) -> dict[str, Any] | None:
    from .error_handling import NodeOOMError, is_out_of_memory

    kind = type(exc).__name__
    text = str(exc)

    # Typed failures first: their class settles it.
    if isinstance(exc, NodeOOMError):
        return _hint("out_of_memory", device=exc.device or None)
    if is_out_of_memory(exc):
        return _hint("out_of_memory")
    if kind == "ScriptPolicyError":
        return _hint("script_policy")
    if kind == "PackMissingError":
        pack = getattr(exc, "pack_id", None)
        if not pack:
            found = re.search(r"pack=([a-z0-9-]+)", text)
            pack = found.group(1) if found else None
        return _hint("missing_pack", pack=pack)
    if isinstance(exc, ModuleNotFoundError):
        name = exc.name or (re.search(r"No module named '([^']+)'", text) or [None, None])[1]
        if name:
            return _hint("missing_package", package=str(name).split(".")[0])
        return None
    if isinstance(exc, FileNotFoundError):
        path = exc.filename
        if path is None:
            quoted = re.search(r"'([^']+)'", text)
            path = quoted.group(1) if quoted else None
        return _hint("file_not_found", path=str(path) if path is not None else None)
    if isinstance(exc, KeyError) and input_ports is not None:
        key = exc.args[0] if exc.args else None
        if (isinstance(key, str) and key in input_ports
                and key not in (provided or ())):
            return _hint("input_not_connected", port=key)
        return None

    # Shape problems.
    m = _MATMUL.search(text)
    if m:
        rows, got, expected, out = m.groups()
        if _is_linear(node_type):
            tensor = _first_tensor(meta)
            shape = list(tensor.get("shape", [])) if tensor else []
            if len(shape) >= 3:
                return _hint("linear_needs_flatten", shape=_fmt_shape(shape),
                             got=int(got), expected=int(expected))
            return _hint("linear_in_features", got=int(got),
                         expected=int(expected), param="in_features")
        return _hint("matmul_shape", a=f"{rows}x{got}", b=f"{expected}x{out}",
                     got=int(got), expected=int(expected))
    m = _CONV_CHANNELS.search(text)
    if m:
        shape, expected, got = m.groups()
        return _hint("conv_channels", expected=int(expected), got=int(got),
                     shape=f"[{shape}]", param="in_channels")
    m = _NORM_FEATURES.search(text)
    if m:
        got, expected = m.groups()
        return _hint("norm_features", expected=int(expected), got=int(got))
    m = _NDIM.search(text)
    if m:
        unbatched, batched, op, shape = m.groups()
        dims = len([s for s in shape.split(",") if s.strip()])
        return _hint("wrong_ndim", op=op, expected=f"{unbatched}D / {batched}D",
                     batched=int(batched), got_ndim=dims, shape=f"[{shape}]")
    m = _CAT.search(text)
    if m:
        dim, expected, got = m.groups()
        return _hint("concat_size_mismatch", dim=int(dim), expected=int(expected),
                     got=int(got))
    m = _SIZE.search(text)
    if m:
        a, b, dim = m.groups()
        return _hint("size_mismatch", a=int(a), b=int(b), dim=int(dim))
    m = _BATCH.search(text)
    if m:
        got, expected = m.groups()
        return _hint("batch_size_mismatch", input=int(got), target=int(expected))
    m = _RESHAPE.search(text)
    if m:
        shape, size = m.groups()
        return _hint("reshape_invalid", shape=shape, size=int(size))

    # Types and devices.
    m = _EMB_DTYPE.search(text)
    if m:
        return _hint("embedding_index_dtype", found=m.group(1))
    target = _TARGET_DTYPE.search(text)
    m = target or _SCALAR.search(text)
    if m:
        expected, found = m.groups()
        # torch 2.14's wording names the target; the older bare wording
        # names labels only inside a classification loss.
        if (expected == "Long" and found in ("Float", "Double", "Half", "BFloat16")
                and (target is not None or _computes_class_loss(node_type))):
            return _hint("labels_not_long", expected=expected, found=found)
        return _hint("dtype_mismatch", a=expected, b=found)
    if "multi-target not supported" in text:
        return _hint("labels_extra_dim")
    m = _SAME_DTYPE.search(text)
    if m:
        return _hint("dtype_mismatch", a=m.group(1), b=m.group(2))
    m = _DEVICES.search(text)
    if m:
        return _hint("device_mismatch", a=m.group(1), b=m.group(2))
    for pattern in (_NOT_ON_DEVICE, _ARG_DEVICE, _PAIR_DEVICE):
        m = pattern.search(text)
        if m:
            return _hint("device_mismatch", a=m.group(1), b=m.group(2))
    m = _TYPE_PAIR.search(text)
    if m:
        a, b = _type_device(m.group(1)), _type_device(m.group(2))
        if a != b:
            return _hint("device_mismatch", a=a, b=b)
        return _hint("dtype_mismatch", a=m.group(1), b=m.group(2))

    # Index ranges.
    m = _TARGET_RANGE.search(text)
    if m:
        # The class count is said only when it is certain: the node got
        # exactly one floating tensor, and it is (batch, classes). With two
        # floating inputs there is no telling which one reached the loss,
        # and a (batch, classes, ...) tensor is left out too; the client
        # then shows the sentence without a number.
        classes = None
        floats = [entry for entry in meta.values()
                  if str(entry.get("dtype", "")).startswith(("float", "bfloat"))]
        if len(floats) == 1:
            shape = floats[0].get("shape") or []
            if len(shape) == 2:
                classes = int(shape[1])
        return _hint("target_out_of_range", target=int(m.group(1)), classes=classes)
    if "index out of range in self" in text and "Embedding" in node_type:
        vocab = params.get("num_embeddings")
        return _hint("embedding_out_of_range",
                     vocab=int(vocab) if isinstance(vocab, (int, float)) else None)

    # Training blew up. Anomaly detection's "Function 'SqrtBackward0'
    # returned nan values" is deliberately NOT matched: it is about a
    # GRADIENT, and the loss it came from can be perfectly finite
    # (``(x.sqrt() * 0).sum()`` at x = 0 is a loss of 0.0 with a NaN
    # gradient), so "the loss became NaN" would be a guess.
    if _LOSS_NAN.search(text):
        return _hint("loss_not_finite")

    return None


def _fmt_shape(shape: list[int]) -> str:
    return "[" + ", ".join(str(s) for s in shape) + "]"
