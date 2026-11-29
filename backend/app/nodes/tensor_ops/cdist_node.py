from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import require_float


class CdistNode(BaseNode):
    NODE_NAME = "Cdist"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Distances between every row of two sets of vectors"
    DETAILS = (
        "Wraps `torch.cdist`: x1 (..., P, D) and x2 (..., R, D) give (..., P, "
        "R), entry [i, j] being the p-norm distance $\\|x1_i - x2_j\\|_p$. "
        "Batch dimensions broadcast. p = 2 is Euclidean, 1 Manhattan."
    )
    KEYWORDS: tuple[str, ...] = (
        "torch.cdist", "cdist", "pairwise distance", "distance matrix", "euclidean distance", "manhattan",
        "nn.PairwiseDistance", "F.pairwise_distance", "nearest neighbour", "距離矩陣", "歐氏距離",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor_a", data_type=DataType.TENSOR, description="First set of vectors (..., P, D)"),
            PortDefinition(name="tensor_b", data_type=DataType.TENSOR, description="Second set of vectors (..., R, D)"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Distances (..., P, R)")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="p", param_type=ParamType.FLOAT, default=2.0, min_value=0.0,
                            description="Order of the p-norm distance (2 = Euclidean, 1 = Manhattan)"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ...core.param_values import float_param

        a = require_float(inputs["tensor_a"], node="Cdist", port="tensor_a")
        b = require_float(inputs["tensor_b"], node="Cdist", port="tensor_b")
        p = float_param(params, "p", node="Cdist", default=2.0, min_value=0.0)
        if a.dim() < 2 or b.dim() < 2 or a.shape[-1] != b.shape[-1]:
            raise ValueError(
                f"Cdist: tensor_a {tuple(a.shape)} and tensor_b {tuple(b.shape)} must be "
                "(..., P, D) and (..., R, D) with the same last dimension D.")
        if b.dtype != a.dtype:
            b = b.to(a.dtype)
        try:
            return {"tensor": torch.cdist(a, b, p=p)}
        except RuntimeError as exc:
            raise ValueError(
                f"Cdist: the batch dimensions of tensor_a {tuple(a.shape)} and tensor_b "
                f"{tuple(b.shape)} do not broadcast: {exc}") from exc
