from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, PortDefinition
from ._unary import apply_unary


class LogNode(BaseNode):
    NODE_NAME = "Log"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Natural logarithm of every element"
    DETAILS = "Wraps `torch.log` (base e): the output has the input's shape; integer input is promoted to float32. log(0) is -inf and a negative element gives NaN. MathFunction offers log2, log10 and log1p."
    KEYWORDS = ("torch.log", "log", "ln", "natural log", "logarithm", "自然對數", "對數")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="log of every element")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return []

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        return {"tensor": apply_unary("log", inputs["tensor"], node="Log")}
