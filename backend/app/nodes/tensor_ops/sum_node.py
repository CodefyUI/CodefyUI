from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, PortDefinition
from ._binary import as_tensor
from ._reduce import all_dims, check_dims, dim_params, read_dims, reduce_inputs


class SumNode(BaseNode):
    NODE_NAME = "Sum"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Add up a tensor over one or more dimensions"
    DETAILS = "Wraps `torch.sum(tensor, dim, keepdim)`. The named dims are removed (kept as length 1 with keepdim); a blank dim sums every element to a scalar. Bool and integer input sum to int64, as in torch."
    KEYWORDS = ("torch.sum", "sum", "total", "reduce_sum", "加總", "總和")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return reduce_inputs()

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Summed tensor")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return dim_params("sums")

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        tensor = as_tensor(inputs["tensor"], name="tensor", node="Sum")
        dims, keepdim = read_dims(params, node="Sum")
        check_dims(tensor, dims, node="Sum")
        d = all_dims(tensor, dims)
        if not d:
            # A 0-d tensor: nothing to reduce over.
            return {"tensor": torch.sum(tensor)}
        return {"tensor": torch.sum(tensor, dim=d, keepdim=keepdim)}
