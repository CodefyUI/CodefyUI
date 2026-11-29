from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ...core.stateful_module import StatefulModuleMixin


def _conv_params(params: dict[str, Any], node: str, *, padding_default: int,
                 output_padding: bool = False) -> dict[str, int]:
    """The conv params as ints, each checked and named in the error."""
    from ...core.param_values import int_param

    out = {
        "in_channels": int_param(params, "in_channels", node=node, default=1, min_value=1),
        "out_channels": int_param(params, "out_channels", node=node, default=32, min_value=1),
        "kernel_size": int_param(params, "kernel_size", node=node, default=3, min_value=1),
        "stride": int_param(params, "stride", node=node, default=1, min_value=1),
        "padding": int_param(params, "padding", node=node, default=padding_default, min_value=0),
    }
    if output_padding:
        value = int_param(params, "output_padding", node=node, default=0, min_value=0)
        if value >= out["stride"]:
            raise ValueError(
                f"{node}: output_padding must be smaller than stride, got "
                f"output_padding {value} and stride {out['stride']}."
            )
        out["output_padding"] = value
    return out


def check_conv_input(tensor: Any, node: str, *, spatial: int, layout: str) -> None:
    """A clear message for a wrong rank or channel count, before torch's."""
    import torch

    if isinstance(tensor, torch.Tensor) and tensor.dim() not in (spatial + 1, spatial + 2):
        raise ValueError(
            f"{node}: the input must be {layout} with or without the batch "
            f"dimension, got shape {tuple(tensor.shape)}."
        )


class Conv3dNode(StatefulModuleMixin, BaseNode):
    NODE_NAME = "Conv3d"
    CATEGORY = "CNN"
    DESCRIPTION = "Slides learnable 3-D kernels over depth, height and width"
    DETAILS = (
        "Backed by nn.Conv3d, for volumes (CT and MRI scans) and video clips. The "
        "input is (N, C, D, H, W) and each of D, H and W becomes "
        "floor((size + 2*padding - kernel_size) / stride) + 1. in_channels must "
        "equal the input's channel count."
    )
    KEYWORDS: tuple[str, ...] = (
        "nn.Conv3d", "conv3d", "F.conv3d", "3d convolution", "volumetric convolution",
        "video convolution", "三維卷積", "3D 卷積",
    )

    structural_params = (
        "in_channels", "out_channels", "kernel_size", "stride", "padding",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor (N, C, D, H, W)"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Convolved output tensor"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="in_channels", param_type=ParamType.INT, default=1, min_value=1, description="Number of input channels"),
            ParamDefinition(name="out_channels", param_type=ParamType.INT, default=32, min_value=1, description="Number of output channels"),
            ParamDefinition(name="kernel_size", param_type=ParamType.INT, default=3, min_value=1, description="Size of the convolving kernel"),
            ParamDefinition(name="stride", param_type=ParamType.INT, default=1, min_value=1, description="Stride of the convolution"),
            ParamDefinition(name="padding", param_type=ParamType.INT, default=1, min_value=0, description="Zero-padding added to all six sides"),
        ]

    def build_module(self, params: dict[str, Any]) -> Any:
        import torch.nn as nn
        return nn.Conv3d(**_conv_params(params, "Conv3d", padding_default=1))

    def execute(self, inputs: dict[str, Any], params: dict[str, Any], *, context: Any = None) -> dict[str, Any]:
        tensor = inputs["tensor"]
        check_conv_input(tensor, "Conv3d", spatial=3, layout="(C, D, H, W)")
        conv = self.get_or_build_module(context, params)
        return {"tensor": conv(self.match_input_dtype(tensor, conv))}
