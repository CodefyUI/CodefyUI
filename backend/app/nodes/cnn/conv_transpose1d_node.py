from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ...core.stateful_module import StatefulModuleMixin
from .conv3d_node import _conv_params, check_conv_input


class ConvTranspose1dNode(StatefulModuleMixin, BaseNode):
    NODE_NAME = "ConvTranspose1d"
    CATEGORY = "CNN"
    DESCRIPTION = "Upsamples a sequence, making it longer"
    DETAILS = (
        "Backed by nn.ConvTranspose1d, also called 1-D deconvolution. The input is "
        "(N, C, L) and the output length is $(L-1)\\times \\text{stride} - "
        "2\\,\\text{padding} + \\text{kernel\\_size} + \\text{output\\_padding}$; "
        "output_padding must be smaller than stride."
    )
    KEYWORDS: tuple[str, ...] = (
        "nn.ConvTranspose1d", "conv_transpose1d", "F.conv_transpose1d",
        "deconvolution", "transposed convolution", "upsample", "反卷積", "轉置卷積",
    )

    structural_params = (
        "in_channels", "out_channels", "kernel_size", "stride", "padding", "output_padding",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor (N, C, L)"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Upsampled output tensor"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="in_channels", param_type=ParamType.INT, default=64, min_value=1, description="Number of input channels"),
            ParamDefinition(name="out_channels", param_type=ParamType.INT, default=32, min_value=1, description="Number of output channels"),
            ParamDefinition(name="kernel_size", param_type=ParamType.INT, default=2, min_value=1, description="Size of the convolving kernel"),
            ParamDefinition(name="stride", param_type=ParamType.INT, default=2, min_value=1, description="Stride of the convolution"),
            ParamDefinition(name="padding", param_type=ParamType.INT, default=0, min_value=0, description="Zero-padding added to both sides"),
            ParamDefinition(name="output_padding", param_type=ParamType.INT, default=0, min_value=0, description="Additional size added to output length"),
        ]

    def build_module(self, params: dict[str, Any]) -> Any:
        import torch.nn as nn
        defaults = {"in_channels": 64, "out_channels": 32, "kernel_size": 2, "stride": 2}
        merged = {**defaults, **params}
        return nn.ConvTranspose1d(**_conv_params(
            merged, "ConvTranspose1d", padding_default=0, output_padding=True))

    def execute(self, inputs: dict[str, Any], params: dict[str, Any], *, context: Any = None) -> dict[str, Any]:
        tensor = inputs["tensor"]
        check_conv_input(tensor, "ConvTranspose1d", spatial=1, layout="(C, L)")
        conv_t = self.get_or_build_module(context, params)
        return {"tensor": conv_t(self.match_input_dtype(tensor, conv_t))}
