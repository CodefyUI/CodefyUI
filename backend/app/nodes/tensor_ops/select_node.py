from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ...core.param_values import int_param
from ._shape_args import check_dim


class SelectNode(BaseNode):
    NODE_NAME = "Select"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Take one index along a dim and drop that dim (x[:, 0])"
    DETAILS = (
        "Wraps `torch.select(tensor, dim, index)`. Shape rule: the `dim` axis is "
        "removed, so (B, T, C) with dim=1 gives (B, C). Negative `dim` and `index` "
        "count from the end, so dim=1, index=-1 is the last time step. Use Slice "
        "with `i:i+1` to keep the dim."
    )
    KEYWORDS: tuple[str, ...] = (
        "torch.select", "select", "take", "pick", "x[:, 0]", "last token", "cls token",
        "選取", "取出",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Tensor with dim removed")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="dim", param_type=ParamType.INT, default=1, description="Dimension to pick from (negative counts from the end)"),
            ParamDefinition(name="index", param_type=ParamType.INT, default=0, description="Index along dim (-1 for the last)"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        tensor = inputs["tensor"]
        if tensor.dim() == 0:
            raise ValueError("Select: the tensor is a scalar (0 dims); there is no dim to pick from.")
        dim = check_dim(tensor, int_param(params, "dim", node="Select", default=1), node="Select")
        index = int_param(params, "index", node="Select", default=0)
        size = tensor.shape[dim]
        if not -size <= index < size:
            raise ValueError(
                f"Select: index={index} is out of range for dim {dim} of size {size} "
                f"(shape {tuple(tensor.shape)}); use 0..{size - 1} or -1 for the last."
            )
        return {"tensor": tensor.select(dim, index)}
