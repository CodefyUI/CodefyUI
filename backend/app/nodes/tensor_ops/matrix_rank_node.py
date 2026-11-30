from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import require_matrix, run_linalg


class MatrixRankNode(BaseNode):
    NODE_NAME = "MatrixRank"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Number of independent rows or columns of a matrix"
    DETAILS = (
        "Wraps `torch.linalg.matrix_rank` on (..., m, n), giving an integer "
        "tensor (...). The rank counts singular values above a tolerance; "
        "leave `atol` and `rtol` at 0 for torch's default (machine epsilon "
        "times the largest singular value times max(m, n)). Not "
        "differentiable. Runs on the CPU when the input is on MPS."
    )
    KEYWORDS: tuple[str, ...] = ("torch.linalg.matrix_rank", "matrix_rank", "rank", "matrix rank", "linear independence", "秩", "矩陣的秩")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Matrix (..., m, n)")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Rank (...), int64")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="atol", param_type=ParamType.FLOAT, default=0.0, min_value=0.0,
                            description="Absolute tolerance on singular values (0 = torch default)"),
            ParamDefinition(name="rtol", param_type=ParamType.FLOAT, default=0.0, min_value=0.0,
                            description="Tolerance relative to the largest singular value (0 = torch default)"),
            ParamDefinition(name="hermitian", param_type=ParamType.BOOL, default=False,
                            description="The input is symmetric (faster, uses eigenvalues)"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ...core.param_values import bool_param, float_param

        x = require_matrix(inputs["tensor"], node="MatrixRank", port="tensor")
        atol = float_param(params, "atol", node="MatrixRank", default=0.0, min_value=0.0)
        rtol = float_param(params, "rtol", node="MatrixRank", default=0.0, min_value=0.0)
        hermitian = bool_param(params, "hermitian", node="MatrixRank", default=False)
        if hermitian and x.shape[-1] != x.shape[-2]:
            raise ValueError(f"MatrixRank: hermitian needs a square matrix, got shape {tuple(x.shape)}.")
        kwargs: dict[str, Any] = {"hermitian": hermitian}
        if atol > 0 or rtol > 0:
            kwargs["atol"] = atol
            kwargs["rtol"] = rtol
        return {"tensor": run_linalg(lambda t: torch.linalg.matrix_rank(t.detach(), **kwargs), x,
                                     node="MatrixRank", what="the singular values did not converge")}
