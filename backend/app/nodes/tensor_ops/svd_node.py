from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import require_matrix, run_linalg


class SVDNode(BaseNode):
    NODE_NAME = "SVD"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Singular value decomposition A = U diag(S) Vh"
    DETAILS = (
        "Wraps `torch.linalg.svd` on (..., m, n) with k = min(m, n). Reduced "
        "(full_matrices off): U (..., m, k), S (..., k) in descending order, "
        "Vh (..., k, n). Full: U (..., m, m) and Vh (..., n, n). Each singular "
        "vector is only defined up to sign, so compare reconstructions, not "
        "factors. Runs on the CPU when the input is on MPS."
    )
    KEYWORDS: tuple[str, ...] = (
        "torch.linalg.svd", "torch.svd", "svd", "singular value decomposition", "singular values",
        "decomposition", "factorization", "奇異值分解",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Matrix (..., m, n)")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="u", data_type=DataType.TENSOR, description="Left singular vectors U"),
            PortDefinition(name="s", data_type=DataType.TENSOR, description="Singular values S, descending"),
            PortDefinition(name="vh", data_type=DataType.TENSOR, description="Right singular vectors, transposed (Vh)"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="full_matrices", param_type=ParamType.BOOL, default=False,
                            description="Return square U and Vh instead of the reduced form"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ...core.param_values import bool_param

        x = require_matrix(inputs["tensor"], node="SVD", port="tensor")
        full = bool_param(params, "full_matrices", node="SVD", default=False)
        u, s, vh = run_linalg(lambda t: torch.linalg.svd(t, full_matrices=full), x,
                              node="SVD", what="the decomposition did not converge (does the input contain NaN or inf?)")
        return {"u": u, "s": s, "vh": vh}
