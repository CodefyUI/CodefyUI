from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, PortDefinition
from ._binary import as_tensor
from ._reduce import all_dims, check_dims, dim_params, read_dims, reduce_inputs


class AllNode(BaseNode):
    NODE_NAME = "All"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "True where every element over the dims is non-zero"
    DETAILS = "Wraps `torch.all(tensor, dim, keepdim)`. Any dtype is accepted (non-zero counts as true); the output is always bool. A blank dim tests every element."
    KEYWORDS = ("torch.all", "all", "and reduce", "every", "全部", "皆為真")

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

        tensor = as_tensor(inputs["tensor"], name="tensor", node="All")
        dims, keepdim = read_dims(params, node="All")
        check_dims(tensor, dims, node="All")
        d = all_dims(tensor, dims)
        if not d:
            # A 0-d tensor: nothing to reduce over.
            out = torch.all(tensor)
        else:
            out = torch.all(tensor, dim=d, keepdim=keepdim)
        # torch keeps uint8 for a uint8 input; the port promises bool.
        return {"tensor": out.to(torch.bool)}
