from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import require_matrix, run_linalg


class QRNode(BaseNode):
    NODE_NAME = "QR"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "QR decomposition: A = Q R, R upper triangular"
    DETAILS = (
        "Wraps `torch.linalg.qr` on (..., m, n) with k = min(m, n). reduced: Q "
        "(..., m, k), R (..., k, n). complete: Q (..., m, m), R (..., m, n). "
        "Columns of Q are defined up to sign. complete mode has no gradient "
        "when m > n. Runs on the CPU when the input is on MPS."
    )
    KEYWORDS: tuple[str, ...] = ("torch.linalg.qr", "torch.qr", "qr", "qr decomposition", "orthogonalize", "gram-schmidt", "QR 分解")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Matrix (..., m, n)")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="q", data_type=DataType.TENSOR, description="Orthonormal factor Q"),
            PortDefinition(name="r", data_type=DataType.TENSOR, description="Upper-triangular factor R"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="mode", param_type=ParamType.SELECT, default="reduced", options=["reduced", "complete"],
                            description="reduced: thin Q; complete: square Q"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        mode = str(params.get("mode") or "reduced")
        if mode not in ("reduced", "complete"):
            raise ValueError(f"QR: mode must be 'reduced' or 'complete', got {mode!r}.")
        x = require_matrix(inputs["tensor"], node="QR", port="tensor")
        q, r = run_linalg(lambda t: torch.linalg.qr(t, mode=mode), x, node="QR", what="the decomposition failed")
        return {"q": q, "r": r}
