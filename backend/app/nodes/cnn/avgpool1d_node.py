from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


class AvgPool1dNode(BaseNode):
    NODE_NAME = "AvgPool1d"
    CATEGORY = "CNN"
    DESCRIPTION = "Average of each window along the length axis"
    DETAILS = (
        "Backed by nn.AvgPool1d. The input is (C, L) or (N, C, L) and the output "
        "length is floor((L + 2*padding - kernel_size) / stride) + 1. With the "
        "defaults, kernel_size 2 and stride 2, the length is halved."
    )
    KEYWORDS: tuple[str, ...] = (
        "nn.AvgPool1d", "avg_pool1d", "F.avg_pool1d", "avgpool1d", "average pooling 1d",
        "temporal pooling", "平均池化", "一維平均池化",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor (N, C, L)"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Pooled output tensor"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="kernel_size", param_type=ParamType.INT, default=2, min_value=1, description="Size of the pooling window"),
            ParamDefinition(name="stride", param_type=ParamType.INT, default=2, description="Stride of the pooling window"),
            ParamDefinition(name="padding", param_type=ParamType.INT, default=0, description="Zero-padding added to both ends"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch
        import torch.nn as nn

        from ...core.param_values import int_param, is_blank

        node = "AvgPool1d"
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
        if isinstance(tensor, torch.Tensor) and tensor.dim() not in (2, 3):
            raise ValueError(
                f"{node}: the input must be (C, L) or (N, C, L), got shape "
                f"{tuple(tensor.shape)}. For a single (L,) signal add the "
                f"channel dimension with an Unsqueeze (dim=0)."
            )
        pool = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=padding)
        return {"tensor": pool(tensor)}
