from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ...core.param_values import int_param
from ._shape_args import check_dim, index_tensor


class IndexSelectNode(BaseNode):
    NODE_NAME = "IndexSelect"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Pick several indices along a dim, in the order given"
    DETAILS = (
        "Wraps `torch.index_select(tensor, dim, index)`. The indices come from the "
        "`index` port (a 1-D integer tensor) or, when nothing is connected, from the "
        "`indices` param such as `0,2,2`. Shape rule: dim `dim` becomes `len(index)`, "
        "every other dim is unchanged. Indices may repeat; negative indices count "
        "from the end."
    )
    KEYWORDS: tuple[str, ...] = (
        "torch.index_select", "index_select", "fancy indexing", "pick rows", "x[idx]",
        "索引選取",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor"),
            PortDefinition(name="index", data_type=DataType.TENSOR, description="1-D integer tensor of indices (overrides the indices param)", optional=True),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Selected entries")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="dim", param_type=ParamType.INT, default=0, description="Dimension to select along"),
            ParamDefinition(name="indices", param_type=ParamType.STRING, default="0", description="Indices as comma-separated ints, used when no index tensor is connected"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        tensor = inputs["tensor"]
        dim = check_dim(tensor, int_param(params, "dim", node="IndexSelect", default=0), node="IndexSelect")
        index = index_tensor(inputs, params, node="IndexSelect")
        if index.dim() > 1:
            raise ValueError(f"IndexSelect: index must be 1-D, got shape {tuple(index.shape)}; use Gather for N-D indices.")
        size = tensor.shape[dim] if tensor.dim() else 1
        index = index.reshape(-1)
        if index.numel() and (int(index.min()) < -size or int(index.max()) >= size):
            raise ValueError(
                f"IndexSelect: an index is out of range for dim {dim} of size {size}; "
                f"got min {int(index.min())}, max {int(index.max())}."
            )
        index = _wrap_negative(index, size)
        return {"tensor": tensor.index_select(dim, index.to(tensor.device))}


def _wrap_negative(index: Any, size: int) -> Any:
    """Negative indices to their positive twins (index_select refuses them)."""
    return index % size if size else index
