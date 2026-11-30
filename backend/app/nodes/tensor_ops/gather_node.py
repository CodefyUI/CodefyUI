from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ...core.param_values import int_param
from ._shape_args import check_dim, index_tensor


def _check_index_shape(node: str, tensor: Any, index: Any, dim: int) -> None:
    if index.dim() != tensor.dim():
        raise ValueError(
            f"{node}: index must have as many dims as the tensor ({tensor.dim()}), "
            f"got index shape {tuple(index.shape)} for tensor {tuple(tensor.shape)}; "
            f"add dims with Unsqueeze."
        )
    for d in range(tensor.dim()):
        if d != dim and index.shape[d] > tensor.shape[d]:
            raise ValueError(
                f"{node}: index size {index.shape[d]} on dim {d} is larger than the "
                f"tensor's {tensor.shape[d]}; only dim {dim} may be larger."
            )
    size = tensor.shape[dim] if tensor.dim() else 1  # a 0-d tensor acts as one entry
    if index.numel() and (int(index.min()) < 0 or int(index.max()) >= size):
        raise ValueError(
            f"{node}: index values must be in 0..{size - 1} for dim {dim}; got min "
            f"{int(index.min())}, max {int(index.max())}."
        )


class GatherNode(BaseNode):
    NODE_NAME = "Gather"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Pick entries along a dim using an index tensor"
    DETAILS = (
        "Wraps `torch.gather(tensor, dim, index)`: `out[i][j] = tensor[i][index[i][j]]` "
        "for dim=1. Shape rule: the output has the index's shape; the index has as "
        "many dims as the tensor and is no larger on any other dim. Typical use: the "
        "log-probability of each target class, `logp.gather(1, target.unsqueeze(1))`."
    )
    KEYWORDS: tuple[str, ...] = ("torch.gather", "gather", "take_along_dim", "收集", "聚集")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor"),
            PortDefinition(name="index", data_type=DataType.TENSOR, description="Integer tensor of indices, same number of dims as the input"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Gathered values, shaped like index")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [ParamDefinition(name="dim", param_type=ParamType.INT, default=1, description="Dimension to gather along")]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        tensor = inputs["tensor"]
        dim = check_dim(tensor, int_param(params, "dim", node="Gather", default=1), node="Gather")
        index = index_tensor(inputs, {}, node="Gather")
        _check_index_shape("Gather", tensor, index, dim)
        return {"tensor": tensor.gather(dim, index.to(tensor.device))}
