from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition

_FILLS = ["zeros", "ones", "full", "rand", "randn"]


class TensorLikeNode(BaseNode):
    NODE_NAME = "TensorLike"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "New tensor shaped like the input: zeros, ones, random"
    DETAILS = (
        "Wraps `torch.zeros_like`, `ones_like`, `full_like`, `rand_like` and "
        "`randn_like`. Only the input's shape, dtype and device are used, never its "
        "values, and the result is not connected to the input's gradient. `rand` "
        "and `randn` need a float input; they draw from the global generator, so a "
        "seeded run repeats."
    )
    KEYWORDS: tuple[str, ...] = (
        "zeros_like", "ones_like", "full_like", "rand_like", "randn_like", "torch.zeros_like",
        "torch.ones_like", "like", "同形狀",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Tensor whose shape, dtype and device to copy")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="New tensor")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="fill", param_type=ParamType.SELECT, default="zeros", options=_FILLS, description="What to fill it with"),
            ParamDefinition(name="value", param_type=ParamType.FLOAT, default=0.0, description="Fill value (for 'full')"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ...core.param_values import float_param

        ref = inputs["tensor"]
        fill = str(params.get("fill", "zeros"))
        if fill in ("rand", "randn"):
            if not ref.is_floating_point():
                raise ValueError(f"TensorLike: {fill} needs a float input, got {ref.dtype}; use zeros/ones/full or Cast first.")
            # CPU draw then move, so a seed means the same numbers on any device.
            draw = torch.rand if fill == "rand" else torch.randn
            return {"tensor": draw(ref.shape, dtype=ref.dtype).to(ref.device)}
        if fill == "zeros":
            return {"tensor": torch.zeros_like(ref)}
        if fill == "ones":
            return {"tensor": torch.ones_like(ref)}
        if fill == "full":
            return {"tensor": torch.full_like(ref, float_param(params, "value", node="TensorLike", default=0.0))}
        raise ValueError(f"TensorLike: fill must be one of {', '.join(_FILLS)}, got {fill!r}.")
