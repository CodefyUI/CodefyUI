from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, PortDefinition
from ._unary import apply_unary


class ExpNode(BaseNode):
    NODE_NAME = "Exp"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "e raised to every element"
    DETAILS = "Wraps `torch.exp`: the output has the input's shape; integer input is promoted to float32. Large inputs (above about 88 in float32) overflow to inf."
    KEYWORDS = ("torch.exp", "exp", "exponential", "e^x", "指數")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="exp of every element")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return []

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        return {"tensor": apply_unary("exp", inputs["tensor"], node="Exp")}
