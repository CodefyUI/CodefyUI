from typing import Any

from ...core.node_base import BaseNode, DataType, PortDefinition
from ._linalg_common import require_tensor


class DotNode(BaseNode):
    NODE_NAME = "Dot"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Dot product of two vectors"
    DETAILS = (
        "Wraps `torch.dot`: two 1-D tensors of the same length give a 0-D "
        "tensor $\\sum_i a_i b_i$. For matrices or batches use MatMul."
    )
    KEYWORDS: tuple[str, ...] = ("torch.dot", "dot", "inner product", "scalar product", "內積", "點積")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor_a", data_type=DataType.TENSOR, description="First 1-D tensor"),
            PortDefinition(name="tensor_b", data_type=DataType.TENSOR, description="Second 1-D tensor, same length"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="0-D tensor a . b")]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        a = require_tensor(inputs["tensor_a"], node="Dot", port="tensor_a")
        b = require_tensor(inputs["tensor_b"], node="Dot", port="tensor_b")
        if a.dim() != 1 or b.dim() != 1 or a.shape[0] != b.shape[0]:
            raise ValueError(
                f"Dot: tensor_a {tuple(a.shape)} and tensor_b {tuple(b.shape)} must both be "
                "1-D with the same length. For matrices use MatMul; flatten with Flatten first.")
        if a.dtype != b.dtype:
            dtype = torch.promote_types(a.dtype, b.dtype)
            a, b = a.to(dtype), b.to(dtype)
        return {"tensor": torch.dot(a, b)}
