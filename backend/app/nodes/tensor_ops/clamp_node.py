from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


class ClampNode(BaseNode):
    NODE_NAME = "Clamp"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Limit every element to a [min, max] range"
    DETAILS = (
        "Wraps `torch.clamp(tensor, min, max)`. Each bound is optional: switch "
        "`use_min` or `use_max` off to leave that side open (with only use_min on "
        "this is ReLU-like `clamp(min=0)`). The output has the input's shape. A float "
        "tensor keeps its dtype; an integer or bool tensor gives int64 when the bounds "
        "are whole numbers and float32 when a bound has a fraction. "
        "When min is greater than max every element becomes max, as in torch."
    )
    KEYWORDS = ("torch.clamp", "torch.clip", "clamp", "clip", "limit", "range", "saturate",
                "clamp_min", "clamp_max", "截斷", "限制範圍")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Clamped tensor")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="use_min", param_type=ParamType.BOOL, default=True, description="Apply the lower bound"),
            ParamDefinition(name="min", param_type=ParamType.FLOAT, default=0.0, description="Lower bound",
                            visible_when={"use_min": True}),
            ParamDefinition(name="use_max", param_type=ParamType.BOOL, default=True, description="Apply the upper bound"),
            ParamDefinition(name="max", param_type=ParamType.FLOAT, default=1.0, description="Upper bound",
                            visible_when={"use_max": True}),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ...core.param_values import bool_param, float_param
        from ._binary import as_tensor

        tensor = as_tensor(inputs["tensor"], name="tensor", node="Clamp")
        use_min = bool_param(params, "use_min", node="Clamp", default=True)
        use_max = bool_param(params, "use_max", node="Clamp", default=True)
        if not (use_min or use_max):
            raise ValueError("Clamp: turn on use_min or use_max; with neither bound there is nothing to clamp.")
        lo = float_param(params, "min", node="Clamp", default=0.0) if use_min else None
        hi = float_param(params, "max", node="Clamp", default=1.0) if use_max else None
        if not (tensor.is_floating_point() or tensor.is_complex()):
            # Keep an integer tensor integer when the bounds are whole numbers.
            if (lo is None or lo.is_integer()) and (hi is None or hi.is_integer()):
                lo = None if lo is None else int(lo)
                hi = None if hi is None else int(hi)
            else:
                tensor = tensor.float()
        return {"tensor": torch.clamp(tensor, min=lo, max=hi)}
