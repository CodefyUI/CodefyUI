from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition

_CHECKS = {"finite": "isfinite", "nan": "isnan", "inf": "isinf"}


class IsFiniteNode(BaseNode):
    NODE_NAME = "IsFinite"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Mask of which elements are finite, NaN, or infinite"
    DETAILS = (
        "Wraps `torch.isfinite`, `torch.isnan` or `torch.isinf`, chosen by `check`. The "
        "output is a bool tensor of the input's shape. Integer and bool tensors are always "
        "finite. Pair with Any to ask whether a loss went NaN."
    )
    KEYWORDS = ("torch.isfinite", "torch.isnan", "torch.isinf", "isfinite", "isnan", "isinf",
                "nan", "inf", "infinity", "非數值", "無限大", "有限")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Bool mask")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="check", param_type=ParamType.SELECT, default="finite", options=list(_CHECKS),
                            description="finite: not NaN and not inf; nan: is NaN; inf: is +inf or -inf"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ._binary import as_tensor

        check = str(params.get("check", "finite") or "finite").strip().lower()
        if check not in _CHECKS:
            raise ValueError(f"IsFinite: check must be one of {', '.join(_CHECKS)}, got {check!r}.")
        tensor = as_tensor(inputs["tensor"], name="tensor", node="IsFinite")
        return {"tensor": getattr(torch, _CHECKS[check])(tensor)}
