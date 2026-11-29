from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, PortDefinition
from ._binary import as_tensor
from ._reduce import check_dims, dim_params, read_dims, reduce_inputs


class ProdNode(BaseNode):
    NODE_NAME = "Prod"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Multiply a tensor's elements together over one or more dimensions"
    DETAILS = "Wraps `torch.prod(tensor, dim, keepdim)`, one dimension at a time when several are named. A blank dim multiplies every element to a scalar. Bool and integer input give int64, as in torch."
    KEYWORDS = ("torch.prod", "prod", "product", "連乘", "乘積")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return reduce_inputs()

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Product tensor")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return dim_params("multiplies")

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        tensor = as_tensor(inputs["tensor"], name="tensor", node="Prod")
        dims, keepdim = read_dims(params, node="Prod")
        check_dims(tensor, dims, node="Prod")
        if dims is None or tensor.dim() == 0:
            out = torch.prod(tensor)
            if keepdim:
                out = out.reshape((1,) * tensor.dim())
            return {"tensor": out}
        # torch.prod takes one dim at a time; reduce the highest first so the
        # remaining indices stay valid when keepdim is off.
        out = tensor
        for d in sorted({x % tensor.dim() for x in dims}, reverse=True):
            out = torch.prod(out, dim=d, keepdim=keepdim)
        return {"tensor": out}
