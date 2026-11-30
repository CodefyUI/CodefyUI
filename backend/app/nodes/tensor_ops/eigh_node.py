from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import require_matrix, run_linalg


class EighNode(BaseNode):
    NODE_NAME = "Eigh"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Eigenvalues and eigenvectors of a symmetric matrix"
    DETAILS = (
        "Wraps `torch.linalg.eigh` on a symmetric (Hermitian) input (..., n, "
        "n): eigenvalues (..., n) in ascending order, eigenvectors (..., n, n) "
        "with one eigenvector per column, so A = V diag(w) V^H (V^H is the "
        "conjugate transpose, plain V^T for a real matrix). Only the triangle "
        "chosen by uplo is read. Eigenvectors are defined up to sign, or up to "
        "a complex phase for complex input. "
        "Runs on the CPU when the input is on MPS."
    )
    KEYWORDS: tuple[str, ...] = (
        "torch.linalg.eigh", "torch.linalg.eigvalsh", "torch.symeig", "eigh", "eig", "eigen", "eigenvalues",
        "eigenvectors", "eigendecomposition", "spectral decomposition", "pca", "特徵值", "特徵向量",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Symmetric matrix (..., n, n)")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="eigenvalues", data_type=DataType.TENSOR, description="Eigenvalues (..., n), ascending"),
            PortDefinition(name="eigenvectors", data_type=DataType.TENSOR, description="Eigenvectors as columns (..., n, n)"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="uplo", param_type=ParamType.SELECT, default="L", options=["L", "U"],
                            description="Which triangle of the input to read: L (lower) or U (upper)"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        uplo = str(params.get("uplo") or "L")
        if uplo not in ("L", "U"):
            raise ValueError(f"Eigh: uplo must be 'L' or 'U', got {uplo!r}.")
        x = require_matrix(inputs["tensor"], node="Eigh", port="tensor", square=True)
        w, v = run_linalg(lambda t: torch.linalg.eigh(t, UPLO=uplo), x, node="Eigh",
                          what="the decomposition did not converge (does the input contain NaN or inf?)")
        return {"eigenvalues": w, "eigenvectors": v}
