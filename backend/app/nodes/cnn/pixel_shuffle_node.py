from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


class PixelShuffleNode(BaseNode):
    NODE_NAME = "PixelShuffle"
    CATEGORY = "CNN"
    DESCRIPTION = "Upsamples r times by turning channels into pixels"
    DETAILS = (
        "Backed by nn.PixelShuffle (sub-pixel convolution upsampling): "
        "(*, C*r*r, H, W) becomes (*, C, H*r, W*r), where r is upscale_factor. "
        "The channel count must be divisible by r*r. Nothing is learned; put a "
        "Conv2d with C*r*r output channels in front of it."
    )
    KEYWORDS: tuple[str, ...] = (
        "nn.PixelShuffle", "pixel_shuffle", "F.pixel_shuffle", "sub-pixel convolution",
        "depth to space", "super resolution", "upsample", "像素重排", "子像素卷積",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor (N, C*r*r, H, W)"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Output tensor (N, C, H*r, W*r)"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="upscale_factor", param_type=ParamType.INT, default=2, min_value=1, description="Factor r that height and width grow by"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch
        import torch.nn as nn

        from ...core.param_values import int_param

        node = "PixelShuffle"
        tensor = inputs["tensor"]
        r = int_param(params, "upscale_factor", node=node, default=2, min_value=1)
        if isinstance(tensor, torch.Tensor):
            if tensor.dim() < 3:
                raise ValueError(
                    f"{node}: the input must be (C, H, W) or (N, C, H, W), got "
                    f"shape {tuple(tensor.shape)}."
                )
            channels = tensor.shape[-3]
            if channels % (r * r):
                raise ValueError(
                    f"{node}: the channel count ({channels}) must be divisible by "
                    f"upscale_factor squared ({r * r})."
                )
        return {"tensor": nn.PixelShuffle(r)(tensor)}
