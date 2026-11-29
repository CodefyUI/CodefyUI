from typing import Any

from ...core.node_base import BaseNode, ParamDefinition, PortDefinition
from ._binary import as_tensor, binary_inputs, binary_output, broadcast_call


class MaximumNode(BaseNode):
    NODE_NAME = "Maximum"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Element-wise larger of two tensors"
    DETAILS = "Wraps `torch.maximum(a, b)`: each output element is the larger of the two inputs at that position (NaN wins). The two shapes broadcast as in torch. For the largest value inside one tensor use the Max reduction."
    KEYWORDS = ("torch.maximum", "maximum", "max", "elementwise max", "最大值", "取大")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return binary_inputs()

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return binary_output("Element-wise maximum")

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return []

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        a = as_tensor(inputs["tensor_a"], name="tensor_a", node="Maximum")
        b = as_tensor(inputs["tensor_b"], name="tensor_b", node="Maximum")
        return {"tensor": broadcast_call(torch.maximum, a, b, node="Maximum")}
