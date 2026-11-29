from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition

_OPS = {"eq": "eq", "ne": "ne", "gt": "gt", "ge": "ge", "lt": "lt", "le": "le"}


class CompareNode(BaseNode):
    NODE_NAME = "Compare"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Compare elements (==, >, < ...) into a bool mask"
    DETAILS = (
        "Wraps `torch.eq`, `torch.ne`, `torch.gt`, `torch.ge`, `torch.lt` or `torch.le`. "
        "The right side is the `tensor_b` input when connected (shapes broadcast as in "
        "torch), otherwise the `value` param as one number, compared exactly with an "
        "integer tensor (torch alone would round large integers to float32). The "
        "output is always a bool tensor of the broadcast shape; feed it to Where, "
        "MaskedFill or Any/All. Not differentiable."
    )
    KEYWORDS = ("torch.eq", "torch.ne", "torch.gt", "torch.ge", "torch.lt", "torch.le",
                "torch.greater", "torch.less", "compare", "comparison", "equal", "greater",
                "less", "==", "!=", ">", "<", "mask", "比較", "大於", "小於", "等於")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor_a", data_type=DataType.TENSOR, description="Left side"),
            PortDefinition(name="tensor_b", data_type=DataType.TENSOR, optional=True,
                           description="Right side (optional; overrides the value param)"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Bool mask")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="op", param_type=ParamType.SELECT, default="gt", options=list(_OPS),
                            description="eq ==, ne !=, gt >, ge >=, lt <, le <="),
            ParamDefinition(name="value", param_type=ParamType.FLOAT, default=0.0,
                            description="Right side used when tensor_b is not connected"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ...core.param_values import float_param
        from ._binary import as_tensor, broadcast_call

        op = str(params.get("op", "gt") or "gt").strip().lower()
        if op not in _OPS:
            raise ValueError(f"Compare: op must be one of {', '.join(_OPS)}, got {op!r}.")
        fn = getattr(torch, _OPS[op])
        a = as_tensor(inputs["tensor_a"], name="tensor_a", node="Compare")
        b_in = inputs.get("tensor_b")
        if b_in is not None:
            b = as_tensor(b_in, name="tensor_b", node="Compare")
            return {"tensor": broadcast_call(fn, a, b, node="Compare")}
        raw = params.get("value")
        if isinstance(raw, int) and not isinstance(raw, bool):
            value: float | int = raw  # keep a big int exact; float() would round it
        else:
            value = float_param(params, "value", node="Compare", default=0.0)
        if a.dtype != torch.bool and not (a.is_floating_point() or a.is_complex()):
            return {"tensor": _compare_int_tensor(op, fn, a, value)}
        return {"tensor": fn(a, value)}


_PY_OPS = {
    "eq": lambda x, y: x == y, "ne": lambda x, y: x != y,
    "gt": lambda x, y: x > y, "ge": lambda x, y: x >= y,
    "lt": lambda x, y: x < y, "le": lambda x, y: x <= y,
}


def _compare_int_tensor(op: str, fn: Any, a: Any, value: float | int) -> Any:
    """Compare an integer tensor with one number exactly.

    torch compares an integer tensor with a Python float in float32, which
    rounds integers above 2**24 (16777217 == 16777216.0 is True there), and
    with an int outside the dtype's range it wraps (uint8 5 > -1 is False).
    Instead the number becomes the integer threshold that gives the same
    answer, and a threshold outside the dtype's range gives a constant mask.
    """
    import math

    import torch

    info = torch.iinfo(a.dtype)
    py = _PY_OPS[op]
    if isinstance(value, float) and not math.isfinite(value):
        return torch.full(a.shape, py(info.min, value), dtype=torch.bool, device=a.device)
    if isinstance(value, float) and not value.is_integer():
        if op in ("eq", "ne"):
            # No integer equals a fractional number.
            return torch.full(a.shape, op == "ne", dtype=torch.bool, device=a.device)
        # x > 2.5 is x > 2, x <= 2.5 is x <= 2, x >= 2.5 is x >= 3, x < 2.5 is x < 3.
        threshold = math.floor(value) if op in ("gt", "le") else math.ceil(value)
    else:
        threshold = int(value)
    if not info.min <= threshold <= info.max:
        # Every element of the dtype sits on the same side of the threshold.
        return torch.full(a.shape, py(info.min, threshold), dtype=torch.bool, device=a.device)
    return fn(a, threshold)
