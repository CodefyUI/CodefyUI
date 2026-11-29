from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import common_dtype, require_float


class PairwiseDistanceNode(BaseNode):
    NODE_NAME = "PairwiseDistance"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "p-norm distance between matching vectors in two tensors"
    DETAILS = (
        "Wraps `torch.nn.functional.pairwise_distance`: $\\|a_i - b_i + "
        "\\epsilon\\|_p$ over the last dimension, which is removed (kept as "
        "size 1 with keepdim); other dimensions broadcast. For the distance "
        "from every row of one set to every row of another use Cdist."
    )
    KEYWORDS: tuple[str, ...] = (
        "F.pairwise_distance", "torch.nn.functional.pairwise_distance", "nn.PairwiseDistance",
        "pairwise distance", "distance", "euclidean distance", "l2 distance", "成對距離", "距離",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor_a", data_type=DataType.TENSOR, description="First tensor (..., D)"),
            PortDefinition(name="tensor_b", data_type=DataType.TENSOR, description="Second tensor (..., D), broadcastable"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Distances (...)")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="p", param_type=ParamType.FLOAT, default=2.0, min_value=0.0,
                            description="Order of the norm (2 = Euclidean, 1 = Manhattan)"),
            ParamDefinition(name="eps", param_type=ParamType.FLOAT, default=1e-6, min_value=0.0,
                            description="Small value added to the difference to avoid a zero norm"),
            ParamDefinition(name="keepdim", param_type=ParamType.BOOL, default=False,
                            description="Keep the vector dimension as size 1"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch.nn.functional as F

        from ...core.param_values import bool_param, float_param

        node = "PairwiseDistance"
        a = require_float(inputs["tensor_a"], node=node, port="tensor_a")
        b = require_float(inputs["tensor_b"], node=node, port="tensor_b")
        p = float_param(params, "p", node=node, default=2.0, min_value=0.0)
        eps = float_param(params, "eps", node=node, default=1e-6, min_value=0.0)
        keepdim = bool_param(params, "keepdim", node=node, default=False)
        a, b = common_dtype(a, b, node=node, real_only=True)
        if a.dim() == 0 or b.dim() == 0 or a.shape[-1] != b.shape[-1]:
            raise ValueError(
                f"{node}: tensor_a {tuple(a.shape)} and tensor_b {tuple(b.shape)} must end in the "
                "same vector length D.")
        try:
            return {"tensor": F.pairwise_distance(a, b, p=p, eps=eps, keepdim=keepdim)}
        except RuntimeError as exc:
            raise ValueError(
                f"{node}: tensor_a {tuple(a.shape)} and tensor_b {tuple(b.shape)} do not broadcast.") from exc
