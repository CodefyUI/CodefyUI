from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


class AdaptiveMaxPool2dNode(BaseNode):
    NODE_NAME = "AdaptiveMaxPool2d"
    CATEGORY = "CNN"
    DESCRIPTION = "Max-pools each channel to a fixed height and width"
    DETAILS = (
        "Backed by nn.AdaptiveMaxPool2d, which derives the window size from the "
        "input, so (N, C, H, W) becomes (N, C, output_height, output_width) and an "
        "unbatched (C, H, W) becomes (C, output_height, output_width). The 1x1 "
        "default keeps each channel's maximum (global max pooling)."
    )
    KEYWORDS: tuple[str, ...] = (
        "nn.AdaptiveMaxPool2d", "adaptive_max_pool2d", "F.adaptive_max_pool2d",
        "global max pooling", "自適應最大池化", "全域最大池化",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor (N, C, H, W)"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Pooled output tensor with fixed spatial size"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="output_height", param_type=ParamType.INT, default=1, min_value=1, description="Target output height"),
            ParamDefinition(name="output_width", param_type=ParamType.INT, default=1, min_value=1, description="Target output width"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch
        import torch.nn as nn

        from ...core.param_values import int_param

        node = "AdaptiveMaxPool2d"
        tensor = inputs["tensor"]
        height = int_param(params, "output_height", node=node, default=1, min_value=1)
        width = int_param(params, "output_width", node=node, default=1, min_value=1)
        if isinstance(tensor, torch.Tensor) and tensor.dim() not in (3, 4):
            raise ValueError(
                f"{node}: the input must be (C, H, W) or (N, C, H, W), got "
                f"shape {tuple(tensor.shape)}. For a single (H, W) image add "
                f"the channel dimension with an Unsqueeze (dim=0)."
            )
        pool = nn.AdaptiveMaxPool2d(output_size=(height, width))
        return {"tensor": pool(tensor)}
