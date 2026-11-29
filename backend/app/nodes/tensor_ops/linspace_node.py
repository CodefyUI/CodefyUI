from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


class LinspaceNode(BaseNode):
    NODE_NAME = "Linspace"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "A 1-D tensor of evenly spaced points, both ends included"
    DETAILS = (
        "Wraps `torch.linspace(start, end, steps)` (float32). Unlike Arange, both "
        "`start` and `end` are included and you choose the number of points: "
        "start=0, end=1, steps=5 gives [0, 0.25, 0.5, 0.75, 1]. Shape: (steps,)."
    )
    KEYWORDS: tuple[str, ...] = ("torch.linspace", "linspace", "np.linspace", "evenly spaced", "grid", "等距")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return []

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="1-D tensor")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="start", param_type=ParamType.FLOAT, default=0.0, description="First value"),
            ParamDefinition(name="end", param_type=ParamType.FLOAT, default=1.0, description="Last value (included)"),
            ParamDefinition(name="steps", param_type=ParamType.INT, default=5, description="Number of points"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any], *, context: Any = None) -> dict[str, Any]:
        import torch

        from ...core.device_utils import context_device, to_device
        from ...core.param_values import float_param, int_param

        start = float_param(params, "start", node="Linspace", default=0.0)
        end = float_param(params, "end", node="Linspace", default=1.0)
        steps = int_param(params, "steps", node="Linspace", default=5, min_value=0, max_value=100_000_000)
        return {"tensor": to_device(torch.linspace(start, end, steps, dtype=torch.float32), context_device(context))}
