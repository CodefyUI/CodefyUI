from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import require_tensor


class CrossNode(BaseNode):
    NODE_NAME = "Cross"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Cross product of 3-D vectors along a dimension"
    DETAILS = (
        "Wraps `torch.linalg.cross`: the chosen dimension must have size 3 in "
        "both inputs, and both inputs must have the same number of dimensions; "
        "the other dimensions broadcast (a size 1 stretches). The result is perpendicular "
        "to both inputs."
    )
    KEYWORDS: tuple[str, ...] = ("torch.cross", "torch.linalg.cross", "cross", "cross product", "vector product", "叉積", "向量積")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor_a", data_type=DataType.TENSOR, description="Tensor with size 3 along dim"),
            PortDefinition(name="tensor_b", data_type=DataType.TENSOR, description="Tensor with size 3 along dim"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="a x b")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="dim", param_type=ParamType.INT, default=-1, description="Dimension of size 3 holding the vectors"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ...core.param_values import int_param

        a = require_tensor(inputs["tensor_a"], node="Cross", port="tensor_a")
        b = require_tensor(inputs["tensor_b"], node="Cross", port="tensor_b")
        dim = int_param(params, "dim", node="Cross", default=-1)
        for port, t in (("tensor_a", a), ("tensor_b", b)):
            if not -t.dim() <= dim < t.dim() or t.shape[dim] != 3:
                raise ValueError(
                    f"Cross: {port} has shape {tuple(t.shape)}; dim={dim} must name a "
                    "dimension of size 3.")
        try:
            return {"tensor": torch.linalg.cross(a, b, dim=dim)}
        except RuntimeError as exc:
            raise ValueError(
                f"Cross: tensor_a {tuple(a.shape)} and tensor_b {tuple(b.shape)} do not "
                f"broadcast: {exc}") from exc
