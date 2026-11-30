from typing import Any

from ...core.node_base import BaseNode, DataType, PortDefinition
from ._linalg_common import require_tensor


class KronNode(BaseNode):
    NODE_NAME = "Kron"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Kronecker product: a block matrix of a_ij times b"
    DETAILS = (
        "Wraps `torch.kron`: for matrices of shape (m, n) and (p, q) the result "
        "is (m*p, n*q), block [i, j] being $a_{ij} B$. Inputs with different "
        "numbers of dimensions are padded with leading ones."
    )
    KEYWORDS: tuple[str, ...] = ("torch.kron", "kron", "kronecker", "kronecker product", "tensor product", "克羅內克積")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor_a", data_type=DataType.TENSOR, description="First tensor"),
            PortDefinition(name="tensor_b", data_type=DataType.TENSOR, description="Second tensor"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="kron(a, b)")]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        a = require_tensor(inputs["tensor_a"], node="Kron", port="tensor_a")
        b = require_tensor(inputs["tensor_b"], node="Kron", port="tensor_b")
        # kron pads the shorter shape with leading ones, so the result always
        # holds a.numel() * b.numel() elements, whatever the two ranks are.
        size = a.numel() * b.numel()
        if size > 50_000_000:
            raise ValueError(
                f"Kron: tensor_a {tuple(a.shape)} and tensor_b {tuple(b.shape)} would give "
                f"about {size:,} elements; that is too large for one tensor.")
        return {"tensor": torch.kron(a, b)}
