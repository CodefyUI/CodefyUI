from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, PortDefinition
from ._binary import as_tensor
from ._reduce import check_dims, dim_params, read_dims, reduce_inputs


class MaxNode(BaseNode):
    NODE_NAME = "Max"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Largest value over a dimension, and its index"
    DETAILS = (
        "With one dim this wraps `torch.max(tensor, dim, keepdim)` and fills both ports: "
        "`tensor` holds the largest values and `indices` their positions along dim (the same "
        "indices Argmax gives). With several dims it wraps `torch.amax` and `indices` is "
        "empty (None). A blank dim takes the largest of every element and `indices` is the "
        "flat position. Bool and integer input keep their dtype. For the element-wise "
        "largest of two tensors use Maximum."
    )
    KEYWORDS = ("torch.max", "torch.amax", "max", "maximum value", "reduce_max", "最大值")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return reduce_inputs()

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="The largest values"),
            PortDefinition(name="indices", data_type=DataType.TENSOR,
                           description="Positions of the largest values (None when several dims are given)"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return dim_params("takes the largest of")

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        tensor = as_tensor(inputs["tensor"], name="tensor", node="Max")
        dims, keepdim = read_dims(params, node="Max")
        check_dims(tensor, dims, node="Max")
        if dims is None or tensor.dim() == 0:
            if tensor.numel() == 0:
                raise ValueError("Max: the tensor is empty; there is no largest value.")
            values = torch.max(tensor)
            # torch.argmax refuses bool; True/False as 1/0 give the same index.
            indices = torch.argmax(tensor.to(torch.uint8) if tensor.dtype == torch.bool else tensor)
            if keepdim:
                values = values.reshape((1,) * tensor.dim())
                indices = indices.reshape((1,) * tensor.dim())
            return {"tensor": values, "indices": indices}
        empty = [d for d in dims if tensor.shape[d] == 0]
        if empty:
            raise ValueError(
                f"Max: dim {empty[0]} has size 0 (shape {tuple(tensor.shape)}); there is no largest value along it.")
        if len(dims) == 1:
            values, indices = torch.max(tensor, dim=dims[0], keepdim=keepdim)
            return {"tensor": values, "indices": indices}
        return {"tensor": torch.amax(tensor, dim=dims, keepdim=keepdim), "indices": None}
