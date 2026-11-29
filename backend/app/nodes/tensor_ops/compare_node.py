from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition

_OPS = {"eq": "eq", "ne": "ne", "gt": "gt", "ge": "ge", "lt": "lt", "le": "le"}


class CompareNode(BaseNode):
    NODE_NAME = "Compare"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Compare elements (==, !=, >, >=, <, <=) and get a true/false mask"
    DETAILS = (
        "Wraps `torch.eq`, `torch.ne`, `torch.gt`, `torch.ge`, `torch.lt` or `torch.le`. "
        "The right side is the `tensor_b` input when connected (shapes broadcast as in "
        "torch), otherwise the `value` param as one number. The output is always a bool "
        "tensor of the broadcast shape; feed it to Where, MaskedFill or Any/All. Not "
        "differentiable."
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
        value = float_param(params, "value", node="Compare", default=0.0)
        return {"tensor": fn(a, value)}
