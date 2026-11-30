from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ...core.param_values import int_param
from ._shape_args import check_dim


class MoveDimNode(BaseNode):
    NODE_NAME = "MoveDim"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Move one dim to a new position"
    DETAILS = (
        "Wraps `torch.movedim(tensor, source, destination)`. Example: an image "
        "(H, W, C) with source=-1, destination=0 becomes (C, H, W). The other dims "
        "keep their relative order; use Permute to give the full order instead."
    )
    KEYWORDS: tuple[str, ...] = ("torch.movedim", "movedim", "moveaxis", "np.moveaxis", "channels first", "channels last", "移動維度")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Tensor with the dim moved")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="source", param_type=ParamType.INT, default=-1, description="Dim to move"),
            ParamDefinition(name="destination", param_type=ParamType.INT, default=0, description="Where it ends up"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        tensor = inputs["tensor"]
        src = check_dim(tensor, int_param(params, "source", node="MoveDim", default=-1), node="MoveDim", param="source")
        dst = check_dim(tensor, int_param(params, "destination", node="MoveDim", default=0), node="MoveDim", param="destination")
        return {"tensor": tensor.movedim(src, dst)}
