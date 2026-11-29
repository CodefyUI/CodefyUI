from typing import Any

from ...core.node_base import BaseNode, ParamDefinition, PortDefinition
from ._binary import as_tensor, binary_inputs, binary_output, broadcast_call


class MinimumNode(BaseNode):
    NODE_NAME = "Minimum"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Element-wise smaller of two tensors"
    DETAILS = "Wraps `torch.minimum(a, b)`: each output element is the smaller of the two inputs at that position (NaN wins). The two shapes broadcast as in torch."
    KEYWORDS = ("torch.minimum", "minimum", "min", "elementwise min", "最小值", "取小")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return binary_inputs()

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return binary_output("Element-wise minimum")

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return []

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        a = as_tensor(inputs["tensor_a"], name="tensor_a", node="Minimum")
        b = as_tensor(inputs["tensor_b"], name="tensor_b", node="Minimum")
        return {"tensor": broadcast_call(torch.minimum, a, b, node="Minimum")}
