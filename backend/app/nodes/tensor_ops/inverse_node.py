from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import require_matrix, run_linalg


class InverseNode(BaseNode):
    NODE_NAME = "Inverse"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Matrix inverse or pseudo-inverse"
    DETAILS = (
        "mode = inverse wraps `torch.linalg.inv`: the input is (..., n, n) and "
        "must be invertible; a singular matrix stops the run with a message. "
        "mode = pseudo wraps `torch.linalg.pinv`: any (..., m, n) input gives "
        "(..., n, m), and a singular matrix is fine. To solve A x = B prefer "
        "Solve, which is faster and more accurate than multiplying by the inverse."
    )
    KEYWORDS: tuple[str, ...] = (
        "torch.inverse", "torch.linalg.inv", "torch.linalg.pinv", "torch.pinverse", "inv", "inverse",
        "pinv", "pseudo-inverse", "pseudoinverse", "moore-penrose", "反矩陣", "逆矩陣", "偽逆矩陣",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Matrix (..., n, n); any (..., m, n) for pseudo")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Inverse (..., n, n) or pseudo-inverse (..., n, m)")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="mode", param_type=ParamType.SELECT, default="inverse", options=["inverse", "pseudo"],
                            description="inverse: exact inverse of a square invertible matrix; pseudo: Moore-Penrose pseudo-inverse"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        mode = str(params.get("mode") or "inverse")
        if mode not in ("inverse", "pseudo"):
            raise ValueError(f"Inverse: mode must be 'inverse' or 'pseudo', got {mode!r}.")
        if mode == "pseudo":
            x = require_matrix(inputs["tensor"], node="Inverse", port="tensor")
            return {"tensor": run_linalg(torch.linalg.pinv, x, node="Inverse", what="the pseudo-inverse did not converge")}
        x = require_matrix(inputs["tensor"], node="Inverse", port="tensor", square=True)
        return {"tensor": run_linalg(
            torch.linalg.inv, x, node="Inverse",
            what="the matrix is singular (its determinant is 0), so it has no inverse; "
                 "use mode = pseudo for a pseudo-inverse")}
