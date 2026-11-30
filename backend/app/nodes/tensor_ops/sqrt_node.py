from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, PortDefinition
from ._unary import apply_unary


class SqrtNode(BaseNode):
    NODE_NAME = "Sqrt"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Square root of every element"
    DETAILS = "Wraps `torch.sqrt`: the output has the input's shape; integer input is promoted to float32 and a negative element gives NaN."
    KEYWORDS = ("torch.sqrt", "sqrt", "square root", "root", "平方根", "開根號")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="sqrt of every element")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return []

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        return {"tensor": apply_unary("sqrt", inputs["tensor"], node="Sqrt")}
