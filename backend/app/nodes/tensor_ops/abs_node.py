from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, PortDefinition
from ._unary import apply_unary


class AbsNode(BaseNode):
    NODE_NAME = "Abs"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Absolute value of every element"
    DETAILS = "Wraps `torch.abs`: the output has the input's shape and dtype (integer stays integer; bool is promoted to float32)."
    KEYWORDS = ("torch.abs", "torch.absolute", "abs", "absolute", "magnitude", "絕對值")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="abs of every element")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return []

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        return {"tensor": apply_unary("abs", inputs["tensor"], node="Abs")}
