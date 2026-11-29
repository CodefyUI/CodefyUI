from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._unary import UNARY_OPS, apply_unary


class MathFunctionNode(BaseNode):
    NODE_NAME = "MathFunction"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Apply a math function (sqrt, exp, log, sin, ...) to every element"
    DETAILS = (
        "Calls the torch function named by `op` (`torch.sqrt`, `torch.exp`, `torch.log`, "
        "`torch.sin`, `torch.erf` ...) on each element; the output has the input's shape. "
        "abs, neg, sign, square, floor, ceil and round keep an integer dtype; every other "
        "op promotes integer and bool input to float32. Out-of-domain values follow torch: "
        "sqrt and log of a negative number give NaN, log(0) gives -inf."
    )
    KEYWORDS = tuple(f"torch.{name}" for name in UNARY_OPS.values()) + tuple(UNARY_OPS) + (
        "unary", "elementwise", "trigonometry", "math", "數學函數", "三角函數", "指數", "對數",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="op applied to every element")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="op", param_type=ParamType.SELECT, default="sqrt", options=list(UNARY_OPS),
                            description="Function to apply element-wise"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        op = str(params.get("op", "sqrt") or "sqrt").strip().lower()
        return {"tensor": apply_unary(op, inputs["tensor"], node="MathFunction")}
