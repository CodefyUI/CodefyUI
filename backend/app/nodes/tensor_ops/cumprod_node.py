from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._binary import as_tensor


class CumProdNode(BaseNode):
    NODE_NAME = "CumProd"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Running product along a dimension"
    DETAILS = (
        "Wraps `torch.cumprod(tensor, dim)`: element i is the product of elements 0..i "
        "along dim. The output has the input's shape. Bool and integer input give int64, as in torch."
    )
    KEYWORDS = ("torch.cumprod", "cumprod", "cumulative product", "累乘", "累積乘積")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Running product, same shape as the input")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="dim", param_type=ParamType.INT, default=-1, description="Dimension to accumulate along"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ...core.param_values import int_param
        from ._reduce import check_dims

        tensor = as_tensor(inputs["tensor"], name="tensor", node="CumProd")
        dim = int_param(params, "dim", node="CumProd", default=-1)
        check_dims(tensor, (dim,), node="CumProd")
        return {"tensor": torch.cumprod(tensor, dim=dim)}
