from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition

_DTYPES = ["float32", "float64", "float16", "bfloat16", "int64", "int32", "uint8", "bool"]


class CastNode(BaseNode):
    NODE_NAME = "Cast"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Convert a tensor to another dtype, like int64 or bool"
    DETAILS = (
        "Wraps `tensor.to(dtype)`. The shape is unchanged. Float to int truncates "
        "toward zero; any nonzero value becomes True for `bool`. Gradients flow "
        "only between floating dtypes: an int or bool result is cut off from the graph."
    )
    KEYWORDS: tuple[str, ...] = (
        "cast", "dtype", "astype", "tensor.to", ".float()", ".long()", ".int()", ".half()",
        ".bool()", "type conversion", "型別轉換",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Tensor in the new dtype")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="dtype", param_type=ParamType.SELECT, default="float32", options=_DTYPES, description="Target dtype"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        tensor = inputs["tensor"]
        name = str(params.get("dtype", "float32"))
        if name not in _DTYPES:
            raise ValueError(f"Cast: dtype must be one of {', '.join(_DTYPES)}, got {name!r}.")
        return {"tensor": tensor.to(getattr(torch, name))}
