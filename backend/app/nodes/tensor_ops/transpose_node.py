from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ...core.param_values import int_param
from ._shape_args import check_dim


class TransposeNode(BaseNode):
    NODE_NAME = "Transpose"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Swap two dimensions of a tensor"
    DETAILS = (
        "Wraps `torch.transpose(tensor, dim0, dim1)`. Shape rule: sizes of `dim0` "
        "and `dim1` trade places, e.g. (B, T, C) with -2, -1 gives (B, C, T). Use "
        "Permute to reorder more than two dims at once."
    )
    KEYWORDS: tuple[str, ...] = (
        "torch.transpose", "transpose", "swapaxes", "swapdims", ".T", ".mT", "轉置",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Transposed tensor")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="dim0", param_type=ParamType.INT, default=-2, description="First dimension to swap"),
            ParamDefinition(name="dim1", param_type=ParamType.INT, default=-1, description="Second dimension to swap"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        tensor = inputs["tensor"]
        dim0 = check_dim(tensor, int_param(params, "dim0", node="Transpose", default=-2), node="Transpose", param="dim0")
        dim1 = check_dim(tensor, int_param(params, "dim1", node="Transpose", default=-1), node="Transpose", param="dim1")
        return {"tensor": tensor.transpose(dim0, dim1)}
