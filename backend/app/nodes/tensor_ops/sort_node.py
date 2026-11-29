from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ...core.param_values import bool_param, int_param
from ._shape_args import check_dim


class SortNode(BaseNode):
    NODE_NAME = "Sort"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Sort values along a dim; also gives where each came from"
    DETAILS = (
        "Wraps `torch.sort(tensor, dim, descending, stable=True)`. Both outputs "
        "have the input's shape: `values` is sorted along `dim`, and `indices` "
        "(int64) is the position each value had, which is `torch.argsort`. Equal "
        "values keep their original order."
    )
    KEYWORDS: tuple[str, ...] = ("torch.sort", "sort", "argsort", "torch.argsort", "order", "rank", "排序")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="values", data_type=DataType.TENSOR, description="Sorted values"),
            PortDefinition(name="indices", data_type=DataType.TENSOR, description="Original positions (argsort)"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="dim", param_type=ParamType.INT, default=-1, description="Dimension to sort along"),
            ParamDefinition(name="descending", param_type=ParamType.BOOL, default=False, description="Largest first"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        tensor = inputs["tensor"]
        dim = check_dim(tensor, int_param(params, "dim", node="Sort", default=-1), node="Sort")
        descending = bool_param(params, "descending", node="Sort", default=False)
        values, indices = tensor.sort(dim=dim, descending=descending, stable=True)
        return {"values": values, "indices": indices}
