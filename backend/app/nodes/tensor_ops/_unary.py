"""The element-wise functions MathFunction offers, shared with Sqrt, Exp, Log, Abs."""

from typing import Any

#: op name -> torch function name. Every one keeps the input's shape.
UNARY_OPS: dict[str, str] = {
    "sqrt": "sqrt", "rsqrt": "rsqrt", "exp": "exp", "log": "log", "log2": "log2",
    "log10": "log10", "log1p": "log1p", "expm1": "expm1", "abs": "abs", "neg": "neg",
    "sign": "sign", "square": "square", "reciprocal": "reciprocal", "sin": "sin",
    "cos": "cos", "tan": "tan", "tanh": "tanh", "sigmoid": "sigmoid", "floor": "floor",
    "ceil": "ceil", "round": "round", "erf": "erf",
}

#: Ops that keep an integer (or bool for none) dtype; the rest need float input.
_INT_SAFE = {"abs", "neg", "sign", "square", "floor", "ceil", "round"}


def apply_unary(op: str, tensor: Any, *, node: str) -> Any:
    import torch

    from ._binary import as_tensor

    if op not in UNARY_OPS:
        raise ValueError(f"{node}: op must be one of {', '.join(UNARY_OPS)}, got {op!r}.")
    tensor = as_tensor(tensor, name="tensor", node=node)
    if tensor.dtype == torch.bool or (
        op not in _INT_SAFE and not (tensor.is_floating_point() or tensor.is_complex())
    ):
        # torch has no sqrt/exp/... for integer tensors, and no neg/abs for
        # bool ones; promote to float32 the way Mean does.
        tensor = tensor.to(torch.float32)
    return getattr(torch, UNARY_OPS[op])(tensor)
