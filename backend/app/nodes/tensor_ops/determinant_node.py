from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import on_cpu_if_mps, require_matrix


class DeterminantNode(BaseNode):
    NODE_NAME = "Determinant"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Determinant of a square matrix, optionally as a log"
    DETAILS = (
        "Wraps `torch.linalg.det` for an input of shape (..., n, n); the "
        "output has shape (...). With log on it wraps `torch.linalg.slogdet` "
        "and returns $\\log|\\det A|$ on `tensor`, which stays finite where "
        "the determinant itself would overflow or underflow. `sign` always "
        "comes from slogdet: -1, 0 or 1 for a real matrix, so it stays right "
        "when det underflows to 0, and $\\det A / |\\det A|$ (a complex number "
        "of length 1, or 0) for a complex matrix."
    )
    KEYWORDS: tuple[str, ...] = (
        "torch.det", "torch.linalg.det", "torch.linalg.slogdet", "torch.logdet", "det", "determinant",
        "slogdet", "logdet", "log determinant", "行列式",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Square matrix (..., n, n)")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="det(A), or log|det(A)| when log is on"),
            PortDefinition(name="sign", data_type=DataType.TENSOR, description="Sign of det(A): -1, 0 or 1 (unit phase for complex)"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="log", param_type=ParamType.BOOL, default=False,
                            description="Return log|det| (via slogdet) instead of det"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ...core.param_values import bool_param

        x = require_matrix(inputs["tensor"], node="Determinant", port="tensor", square=True)
        if bool_param(params, "log", node="Determinant", default=False):
            sign, logabs = on_cpu_if_mps(torch.linalg.slogdet, x)
            return {"tensor": logabs, "sign": sign}
        det = on_cpu_if_mps(torch.linalg.det, x)
        # The sign of a det that underflowed to 0 is 0, so take it from slogdet,
        # which also handles complex input (torch.sign does not).
        sign, _ = on_cpu_if_mps(torch.linalg.slogdet, x.detach())
        return {"tensor": det, "sign": sign}
