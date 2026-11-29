from typing import Any

from ...core.node_base import BaseNode, ParamDefinition, ParamType, PortDefinition
from ._binary import as_tensor, binary_inputs, binary_output, broadcast_call


class SubtractNode(BaseNode):
    NODE_NAME = "Subtract"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Element-wise a - b of two tensors, with broadcasting"
    DETAILS = "Wraps `torch.sub(a, b, alpha=alpha)`: computes `a - alpha * b`. The two shapes broadcast as in torch, so the output has the broadcast shape."
    KEYWORDS = ("torch.sub", "torch.subtract", "sub", "subtract", "minus", "difference", "-", "減法", "相減")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return binary_inputs()

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return binary_output("Result of a - alpha * b")

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="alpha", param_type=ParamType.FLOAT, default=1.0, description="Multiplier for tensor_b: a - alpha * b"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        a = as_tensor(inputs["tensor_a"], name="tensor_a", node="Subtract")
        b = as_tensor(inputs["tensor_b"], name="tensor_b", node="Subtract")
        from ...core.param_values import float_param

        alpha = float_param(params, "alpha", node="Subtract", default=1.0)
        if alpha == 1:
            return {"tensor": broadcast_call(torch.sub, a, b, node="Subtract")}
        if not (a.is_floating_point() or a.is_complex() or b.is_floating_point() or b.is_complex()):
            if alpha.is_integer():
                return {"tensor": broadcast_call(lambda x, y: torch.sub(x, y, alpha=int(alpha)), a, b, node="Subtract")}
            # A fractional alpha on integers: compute in float rather than
            # truncate the scaled term.
            a, b = a.float(), b.float()
        return {"tensor": broadcast_call(lambda x, y: torch.sub(x, y, alpha=alpha), a, b, node="Subtract")}
