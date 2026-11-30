from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition

_DTYPES = ["float32", "int64"]


class ArangeNode(BaseNode):
    NODE_NAME = "Arange"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "1-D tensor counting from start to stop by step"
    DETAILS = (
        "Wraps `torch.arange(start, end, step)`. The stop value is NOT included, as "
        "with Python's `range`: start=0, end=5 gives [0, 1, 2, 3, 4]. Shape rule: "
        "`ceil((end - start) / step)` entries. `int64` suits positions and indices "
        "(for example an Embedding input), `float32` everything else. With int64, "
        "start, end and step must be whole numbers. Use Linspace "
        "to fix the number of points instead of the step."
    )
    KEYWORDS: tuple[str, ...] = ("torch.arange", "arange", "range", "np.arange", "positions", "等差數列", "序列")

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
            ParamDefinition(name="end", param_type=ParamType.FLOAT, default=10.0, description="Stop value (not included)"),
            ParamDefinition(name="step", param_type=ParamType.FLOAT, default=1.0, description="Gap between values (negative counts down)"),
            ParamDefinition(name="dtype", param_type=ParamType.SELECT, default="float32", options=_DTYPES, description="Element type"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any], *, context: Any = None) -> dict[str, Any]:
        import math

        import torch

        from ...core.device_utils import context_device, to_device
        from ...core.param_values import float_param

        start = float_param(params, "start", node="Arange", default=0.0)
        end = float_param(params, "end", node="Arange", default=10.0)
        step = float_param(params, "step", node="Arange", default=1.0)
        dtype = str(params.get("dtype", "float32"))
        if dtype not in _DTYPES:
            raise ValueError(f"Arange: dtype must be float32 or int64, got {dtype!r}.")
        if dtype == "int64":
            # torch truncates a fractional step to an integer one: step=0.5
            # becomes 0, which gives a wrong result on some builds and kills
            # the whole process with SIGFPE on x86. Refuse before torch sees it.
            for name, value in (("start", start), ("end", end), ("step", step)):
                if not math.isfinite(value) or value != int(value):
                    raise ValueError(
                        f"Arange: with dtype int64, {name} must be a whole number, got {value:g}; "
                        f"use dtype float32 for fractional values.")
        if not all(math.isfinite(v) for v in (start, end, step)):
            raise ValueError("Arange: start, end and step must be finite numbers.")
        if step == 0:
            raise ValueError("Arange: step must not be 0.")
        if (end - start) / step < 0:
            raise ValueError(
                f"Arange: step={step:g} moves away from end={end:g} starting at {start:g}; "
                f"use a {'negative' if end < start else 'positive'} step."
            )
        if math.ceil((end - start) / step) > 100_000_000:
            raise ValueError("Arange: that would create more than 100,000,000 values; use a larger step.")
        if dtype == "int64":
            tensor = torch.arange(int(start), int(end), int(step), dtype=torch.int64)
        else:
            tensor = torch.arange(start, end, step, dtype=torch.float32)
        return {"tensor": to_device(tensor, context_device(context))}
