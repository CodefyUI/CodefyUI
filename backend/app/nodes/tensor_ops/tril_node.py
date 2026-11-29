from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ...core.param_values import int_param


def _triangle(node: str, fn: str, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    tensor = inputs["tensor"]
    if tensor.dim() < 2:
        raise ValueError(
            f"{node}: needs a tensor with at least 2 dims (a matrix or a batch of them), "
            f"got shape {tuple(tensor.shape)}."
        )
    diagonal = int_param(params, "diagonal", node=node, default=0)
    return {"tensor": getattr(tensor, fn)(diagonal)}


def _params() -> list[ParamDefinition]:
    return [
        ParamDefinition(name="diagonal", param_type=ParamType.INT, default=0, description="0 is the main diagonal; positive moves it up, negative down"),
    ]


class TrilNode(BaseNode):
    NODE_NAME = "Tril"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Keep the lower triangle of a matrix, zero the rest"
    DETAILS = (
        "Wraps `torch.tril(tensor, diagonal)` on the last two dims; the shape is "
        "unchanged. Entries above the chosen diagonal become 0. `tril` of a ones "
        "matrix is the causal mask of a decoder (1 where a token may attend)."
    )
    KEYWORDS: tuple[str, ...] = ("torch.tril", "tril", "lower triangular", "causal mask", "下三角")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor (..., rows, cols)")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Lower triangle")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return _params()

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        return _triangle("Tril", "tril", inputs, params)


class TriuNode(BaseNode):
    NODE_NAME = "Triu"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Keep the upper triangle of a matrix, zero the rest"
    DETAILS = (
        "Wraps `torch.triu(tensor, diagonal)` on the last two dims; the shape is "
        "unchanged. Entries below the chosen diagonal become 0. `triu` with "
        "diagonal=1 of a ones matrix marks the future positions a causal mask hides."
    )
    KEYWORDS: tuple[str, ...] = ("torch.triu", "triu", "upper triangular", "上三角")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor (..., rows, cols)")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Upper triangle")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return _params()

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        return _triangle("Triu", "triu", inputs, params)
