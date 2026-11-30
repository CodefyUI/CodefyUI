from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, PortDefinition
from ._binary import as_tensor
from ._reduce import all_dims, check_dims, dim_params, read_dims, reduce_inputs


class AnyNode(BaseNode):
    NODE_NAME = "Any"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "True where any element over the dims is non-zero"
    DETAILS = "Wraps `torch.any(tensor, dim, keepdim)`. Any dtype is accepted (non-zero counts as true); the output is always bool. A blank dim tests every element."
    KEYWORDS = ("torch.any", "any", "or reduce", "exists", "任一", "存在")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return reduce_inputs()

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Bool tensor")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return dim_params("tests")

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        tensor = as_tensor(inputs["tensor"], name="tensor", node="Any")
        dims, keepdim = read_dims(params, node="Any")
        check_dims(tensor, dims, node="Any")
        d = all_dims(tensor, dims)
        if not d:
            # A 0-d tensor: nothing to reduce over.
            out = torch.any(tensor)
        else:
            out = torch.any(tensor, dim=d, keepdim=keepdim)
        # torch keeps uint8 for a uint8 input; the port promises bool.
        return {"tensor": out.to(torch.bool)}
