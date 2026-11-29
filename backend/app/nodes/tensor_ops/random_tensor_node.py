from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from .tensor_create_node import parse_shape

_DISTS = ["rand", "randn", "randint"]


class RandomTensorNode(BaseNode):
    NODE_NAME = "RandomTensor"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Random tensor: uniform, normal, or random integers"
    DETAILS = (
        "`rand` wraps `torch.rand` (uniform in [low, high); when high - low is tiny "
        "next to low, float32 rounding can give exactly high), `randn` wraps "
        "`torch.randn` (normal), `randint` wraps "
        "`torch.randint(low, high)` (int64, `high` excluded). For `randn` the values "
        "are `mean + std * randn` with mean = `low` and std = `high`. Draws come "
        "from torch's global generator, the same one TensorCreate uses, so a run "
        "with a seed in the graph settings gives the same numbers every time."
    )
    KEYWORDS: tuple[str, ...] = (
        "torch.rand", "torch.randn", "torch.randint", "rand", "randn", "randint", "random",
        "noise", "gaussian", "uniform", "torch.normal", "隨機", "亂數", "雜訊",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return []

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Random tensor")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="shape", param_type=ParamType.STRING, default="2,3", description="Shape as comma-separated ints (e.g. '2,3')"),
            ParamDefinition(name="distribution", param_type=ParamType.SELECT, default="randn", options=_DISTS, description="rand: uniform, randn: normal, randint: integers"),
            ParamDefinition(name="low", param_type=ParamType.FLOAT, default=0.0, description="rand/randint: lowest value; randn: mean"),
            ParamDefinition(name="high", param_type=ParamType.FLOAT, default=1.0, description="rand/randint: upper bound (excluded); randn: std"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any], *, context: Any = None) -> dict[str, Any]:
        import math

        import torch

        from ...core.device_utils import context_device, to_device
        from ...core.param_values import float_param
        from ._shape_args import check_new_size

        shape = parse_shape(params.get("shape", "2,3"))
        check_new_size(math.prod(shape), 8, node="RandomTensor", what=f"shape {shape}")
        dist = str(params.get("distribution", "randn"))
        low = float_param(params, "low", node="RandomTensor", default=0.0)
        high = float_param(params, "high", node="RandomTensor", default=1.0)
        if dist == "rand":
            if high <= low:
                raise ValueError(f"RandomTensor: high ({high:g}) must be larger than low ({low:g}).")
            tensor = low + (high - low) * torch.rand(*shape)
        elif dist == "randn":
            if high < 0:
                raise ValueError(f"RandomTensor: for randn, high is the std and must be >= 0, got {high:g}.")
            tensor = low + high * torch.randn(*shape)
        elif dist == "randint":
            if low != int(low) or high != int(high):
                raise ValueError(f"RandomTensor: randint needs whole numbers for low and high, got {low:g}, {high:g}.")
            if high <= low:
                raise ValueError(f"RandomTensor: high ({high:g}) must be larger than low ({low:g}); high is excluded.")
            tensor = torch.randint(int(low), int(high), shape)
        else:
            raise ValueError(f"RandomTensor: distribution must be one of {', '.join(_DISTS)}, got {dist!r}.")
        # Drawn on CPU so the same seed gives the same numbers on every device.
        return {"tensor": to_device(tensor, context_device(context))}
