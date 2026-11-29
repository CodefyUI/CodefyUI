from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import require_matrix, run_linalg


class CholeskyNode(BaseNode):
    NODE_NAME = "Cholesky"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Cholesky factor L with A = L L^T"
    DETAILS = (
        "Wraps `torch.linalg.cholesky` on (..., n, n); the output has the same "
        "shape, lower triangular (upper with upper on, A = U^T U). Only one "
        "triangle of A is read: the lower one, or the upper one with upper on. A matrix that is not positive definite "
        "stops the run with a message. Runs on the CPU when the input is on MPS."
    )
    KEYWORDS: tuple[str, ...] = ("torch.linalg.cholesky", "torch.cholesky", "cholesky", "cholesky decomposition", "positive definite", "喬列斯基分解")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Symmetric positive-definite matrix (..., n, n)")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Triangular factor (..., n, n)")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="upper", param_type=ParamType.BOOL, default=False,
                            description="Return the upper factor U instead of L"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ...core.param_values import bool_param

        upper = bool_param(params, "upper", node="Cholesky", default=False)
        x = require_matrix(inputs["tensor"], node="Cholesky", port="tensor", square=True)
        return {"tensor": run_linalg(
            lambda t: torch.linalg.cholesky(t, upper=upper), x, node="Cholesky",
            what="the matrix is not symmetric positive definite (some leading minor is <= 0)")}
