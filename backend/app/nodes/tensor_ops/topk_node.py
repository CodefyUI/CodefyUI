from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ...core.param_values import bool_param, int_param
from ._shape_args import check_dim


class TopKNode(BaseNode):
    NODE_NAME = "TopK"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "The k largest or smallest values along a dim"
    DETAILS = (
        "Wraps `torch.topk(tensor, k, dim, largest, sorted=True)`. Shape rule: dim "
        "`dim` becomes `k`, other dims are unchanged. `indices` (int64) are positions "
        "along `dim`, ready for Gather. Typical uses: top-5 accuracy, top-k sampling."
    )
    KEYWORDS: tuple[str, ...] = ("torch.topk", "topk", "top-k", "top k", "k largest", "kthvalue", "前 k 大")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="values", data_type=DataType.TENSOR, description="The k values, sorted"),
            PortDefinition(name="indices", data_type=DataType.TENSOR, description="Their positions along dim"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="k", param_type=ParamType.INT, default=5, description="How many values to keep"),
            ParamDefinition(name="dim", param_type=ParamType.INT, default=-1, description="Dimension to search along"),
            ParamDefinition(name="largest", param_type=ParamType.BOOL, default=True, description="Largest values (off: smallest)"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        tensor = inputs["tensor"]
        dim = check_dim(tensor, int_param(params, "dim", node="TopK", default=-1), node="TopK")
        size = tensor.shape[dim] if tensor.dim() else 1
        k = int_param(params, "k", node="TopK", default=5, min_value=0)
        if tensor.dim() == 0 and k != 1:
            # torch.topk returns the scalar itself even for k=0.
            raise ValueError(f"TopK: the tensor is a scalar (0 dims), so k must be 1, got {k}.")
        if k > size:
            raise ValueError(
                f"TopK: k={k} is larger than dim {dim}, which has size {size} "
                f"(shape {tuple(tensor.shape)}); use k <= {size}."
            )
        largest = bool_param(params, "largest", node="TopK", default=True)
        values, indices = tensor.topk(k, dim=dim, largest=largest, sorted=True)
        return {"values": values, "indices": indices}
