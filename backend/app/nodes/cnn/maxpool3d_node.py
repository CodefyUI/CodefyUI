from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


class MaxPool3dNode(BaseNode):
    NODE_NAME = "MaxPool3d"
    CATEGORY = "CNN"
    DESCRIPTION = "Largest value in each 3-D window; depth, height and width shrink"
    DETAILS = (
        "Backed by nn.MaxPool3d. The input is (C, D, H, W) or (N, C, D, H, W) and "
        "each of D, H and W becomes floor((size + 2*padding - kernel_size) / "
        "stride) + 1. With the defaults, kernel_size 2 and stride 2, each is halved."
    )
    KEYWORDS: tuple[str, ...] = (
        "nn.MaxPool3d", "max_pool3d", "F.max_pool3d", "maxpool3d", "max pooling 3d",
        "volumetric pooling", "最大池化", "三維最大池化",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor (N, C, D, H, W)"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Pooled output tensor"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="kernel_size", param_type=ParamType.INT, default=2, min_value=1, description="Size of the max pooling window"),
            ParamDefinition(name="stride", param_type=ParamType.INT, default=2, description="Stride of the pooling window"),
            ParamDefinition(name="padding", param_type=ParamType.INT, default=0, description="Padding added to all six sides"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch
        import torch.nn as nn

        from ...core.param_values import int_param, is_blank

        node = "MaxPool3d"
        tensor = inputs["tensor"]
        kernel_size = int_param(params, "kernel_size", node=node, default=2, min_value=1)
        # A blank stride means "same as kernel_size", as in torch.
        stride = (None if "stride" in params and is_blank(params["stride"])
                  else int_param(params, "stride", node=node, default=2, min_value=1))
        padding = int_param(params, "padding", node=node, default=0, min_value=0)
        if padding * 2 > kernel_size:
            raise ValueError(
                f"{node}: padding must be at most half of kernel_size, got "
                f"padding {padding} and kernel_size {kernel_size}."
            )
        if isinstance(tensor, torch.Tensor) and tensor.dim() not in (4, 5):
            raise ValueError(
                f"{node}: the input must be (C, D, H, W) or (N, C, D, H, W), got "
                f"shape {tuple(tensor.shape)}. For a single (D, H, W) volume add "
                f"the channel dimension with an Unsqueeze (dim=0)."
            )
        pool = nn.MaxPool3d(kernel_size=kernel_size, stride=stride, padding=padding)
        return {"tensor": pool(tensor)}
