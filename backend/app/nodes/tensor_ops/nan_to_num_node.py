from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


class NanToNumNode(BaseNode):
    NODE_NAME = "NanToNum"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Replace NaN and infinite values with ordinary numbers"
    DETAILS = (
        "Wraps `torch.nan_to_num(tensor, nan, posinf, neginf)`. NaN becomes `nan`; +inf and "
        "-inf become `posinf` and `neginf` when their switches are on, otherwise the largest "
        "and smallest finite value of the dtype, as in torch. A replacement value must "
        "fit in the dtype (float16 holds at most 65504). The output has the input's "
        "shape and dtype; gradients flow through the untouched elements."
    )
    KEYWORDS = ("torch.nan_to_num", "nan_to_num", "nan", "inf", "replace nan", "clean", "替換NaN", "非數值")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Tensor without NaN or inf")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="nan", param_type=ParamType.FLOAT, default=0.0, description="Value that replaces NaN"),
            ParamDefinition(name="use_posinf", param_type=ParamType.BOOL, default=False,
                            description="Replace +inf with posinf (off: the dtype's largest value)"),
            ParamDefinition(name="posinf", param_type=ParamType.FLOAT, default=0.0, description="Value that replaces +inf",
                            visible_when={"use_posinf": True}),
            ParamDefinition(name="use_neginf", param_type=ParamType.BOOL, default=False,
                            description="Replace -inf with neginf (off: the dtype's smallest value)"),
            ParamDefinition(name="neginf", param_type=ParamType.FLOAT, default=0.0, description="Value that replaces -inf",
                            visible_when={"use_neginf": True}),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ...core.param_values import bool_param, float_param
        from ._binary import as_tensor

        tensor = as_tensor(inputs["tensor"], name="tensor", node="NanToNum")
        nan = float_param(params, "nan", node="NanToNum", default=0.0)
        posinf = (float_param(params, "posinf", node="NanToNum", default=0.0)
                  if bool_param(params, "use_posinf", node="NanToNum", default=False) else None)
        neginf = (float_param(params, "neginf", node="NanToNum", default=0.0)
                  if bool_param(params, "use_neginf", node="NanToNum", default=False) else None)
        if tensor.is_floating_point() or tensor.is_complex():
            # A replacement beyond the dtype's range would round back to
            # inf (1e9 in float16), so the "clean" output would not be clean.
            info = torch.finfo(tensor.dtype)
            for name, value in (("nan", nan), ("posinf", posinf), ("neginf", neginf)):
                if value is not None and not (-info.max <= value <= info.max):
                    raise ValueError(
                        f"NanToNum: {name}={value:g} does not fit in {tensor.dtype} "
                        f"(largest finite value {info.max:g}); pick a smaller value.")
        return {"tensor": torch.nan_to_num(tensor, nan=nan, posinf=posinf, neginf=neginf)}
