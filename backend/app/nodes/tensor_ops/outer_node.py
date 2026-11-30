from typing import Any

from ...core.node_base import BaseNode, DataType, PortDefinition
from ._linalg_common import require_tensor


class OuterNode(BaseNode):
    NODE_NAME = "Outer"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Outer product of two vectors: every a_i times every b_j"
    DETAILS = (
        "Wraps `torch.outer`: a 1-D tensor of length N and one of length M give "
        "an N x M matrix with entry $[i, j] = a_i b_j$."
    )
    KEYWORDS: tuple[str, ...] = ("torch.outer", "torch.ger", "outer", "outer product", "外積", "外積矩陣")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor_a", data_type=DataType.TENSOR, description="1-D tensor of length N"),
            PortDefinition(name="tensor_b", data_type=DataType.TENSOR, description="1-D tensor of length M"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="N x M matrix")]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        a = require_tensor(inputs["tensor_a"], node="Outer", port="tensor_a")
        b = require_tensor(inputs["tensor_b"], node="Outer", port="tensor_b")
        if a.dim() != 1 or b.dim() != 1:
            raise ValueError(
                f"Outer: tensor_a {tuple(a.shape)} and tensor_b {tuple(b.shape)} must both be 1-D.")
        # The result has len(a) * len(b) values: two long vectors (a typo, or
        # a flattened image wired in by mistake) would ask for tens of gigabytes.
        from ._shape_args import check_new_size
        check_new_size(a.numel() * b.numel(), torch.result_type(a, b).itemsize, node="Outer",
                       what=f"tensor_a {tuple(a.shape)} times tensor_b {tuple(b.shape)}")
        return {"tensor": torch.outer(a, b)}
