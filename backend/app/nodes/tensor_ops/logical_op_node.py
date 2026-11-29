from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition

_OPS = ["and", "or", "xor", "not"]


class LogicalOpNode(BaseNode):
    NODE_NAME = "LogicalOp"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Combine true/false masks with and, or, xor, or flip one with not"
    DETAILS = (
        "Wraps `torch.logical_and`, `torch.logical_or`, `torch.logical_xor` and "
        "`torch.logical_not`. Any dtype is accepted (non-zero is true) and the output is "
        "always bool. The two shapes broadcast as in torch; `not` uses only tensor_a."
    )
    KEYWORDS = ("torch.logical_and", "torch.logical_or", "torch.logical_xor", "torch.logical_not",
                "logical", "and", "or", "xor", "not", "boolean", "mask", "邏輯運算", "且", "或", "非")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor_a", data_type=DataType.TENSOR, description="First mask"),
            PortDefinition(name="tensor_b", data_type=DataType.TENSOR, optional=True,
                           description="Second mask (not needed for not)"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Bool mask")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="op", param_type=ParamType.SELECT, default="and", options=_OPS,
                            description="and, or, xor (two inputs) or not (tensor_a only)"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ._binary import as_tensor, broadcast_call

        op = str(params.get("op", "and") or "and").strip().lower()
        if op not in _OPS:
            raise ValueError(f"LogicalOp: op must be one of {', '.join(_OPS)}, got {op!r}.")
        a = as_tensor(inputs["tensor_a"], name="tensor_a", node="LogicalOp")
        if op == "not":
            return {"tensor": torch.logical_not(a)}
        if inputs.get("tensor_b") is None:
            raise ValueError(f"LogicalOp: op {op!r} needs the tensor_b input connected.")
        b = as_tensor(inputs["tensor_b"], name="tensor_b", node="LogicalOp")
        return {"tensor": broadcast_call(getattr(torch, f"logical_{op}"), a, b, node="LogicalOp")}
