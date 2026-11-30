from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, PortDefinition
from ._binary import as_tensor
from ._reduce import check_dims, dim_params, read_dims, reduce_inputs


class MinNode(BaseNode):
    NODE_NAME = "Min"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Smallest value over a dimension, and its index"
    DETAILS = (
        "With one dim this wraps `torch.min(tensor, dim, keepdim)` and fills both ports: "
        "`tensor` holds the smallest values and `indices` their positions along dim (the same "
        "indices Argmin gives). With several dims it wraps `torch.amin` and `indices` is "
        "empty (None). A blank dim takes the smallest of every element and `indices` is the "
        "flat position. Bool and integer input keep their dtype. For the element-wise "
        "smallest of two tensors use Minimum."
    )
    KEYWORDS = ("torch.min", "torch.amin", "min", "minimum value", "reduce_min", "最小值")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return reduce_inputs()

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="The smallest values"),
            PortDefinition(name="indices", data_type=DataType.TENSOR,
                           description="Positions of the smallest values (None when several dims are given)"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return dim_params("takes the smallest of")

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        tensor = as_tensor(inputs["tensor"], name="tensor", node="Min")
        dims, keepdim = read_dims(params, node="Min")
        check_dims(tensor, dims, node="Min")
        if dims is None or tensor.dim() == 0:
            if tensor.numel() == 0:
                raise ValueError("Min: the tensor is empty; there is no smallest value.")
            values = torch.min(tensor)
            # torch.argmin refuses bool; True/False as 1/0 give the same index.
            indices = torch.argmin(tensor.to(torch.uint8) if tensor.dtype == torch.bool else tensor)
            if keepdim:
                values = values.reshape((1,) * tensor.dim())
                indices = indices.reshape((1,) * tensor.dim())
            return {"tensor": values, "indices": indices}
        empty = [d for d in dims if tensor.shape[d] == 0]
        if empty:
            raise ValueError(
                f"Min: dim {empty[0]} has size 0 (shape {tuple(tensor.shape)}); there is no smallest value along it.")
        if len(dims) == 1:
            values, indices = torch.min(tensor, dim=dims[0], keepdim=keepdim)
            return {"tensor": values, "indices": indices}
        return {"tensor": torch.amin(tensor, dim=dims, keepdim=keepdim), "indices": None}
