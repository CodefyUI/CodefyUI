from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


class AdaptiveAvgPool1dNode(BaseNode):
    NODE_NAME = "AdaptiveAvgPool1d"
    CATEGORY = "CNN"
    DESCRIPTION = "Averages each channel to a fixed length"
    DETAILS = (
        "Backed by nn.AdaptiveAvgPool1d, which derives the window size from the "
        "input, so any (N, C, L) input becomes (N, C, output_size). The default "
        "of 1 reduces each channel to a single number (global average pooling)."
    )
    KEYWORDS: tuple[str, ...] = (
        "nn.AdaptiveAvgPool1d", "adaptive_avg_pool1d", "F.adaptive_avg_pool1d",
        "global average pooling", "GAP", "自適應平均池化", "全域平均池化",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor (N, C, L)"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Pooled output tensor with fixed length"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="output_size", param_type=ParamType.INT, default=1, min_value=1, description="Target output length"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch
        import torch.nn as nn

        from ...core.param_values import int_param

        node = "AdaptiveAvgPool1d"
        tensor = inputs["tensor"]
        output_size = int_param(params, "output_size", node=node, default=1, min_value=1)
        if isinstance(tensor, torch.Tensor) and tensor.dim() not in (2, 3):
            raise ValueError(
                f"{node}: the input must be (C, L) or (N, C, L), got shape "
                f"{tuple(tensor.shape)}. For a single (L,) signal add the "
                f"channel dimension with an Unsqueeze (dim=0)."
            )
        pool = nn.AdaptiveAvgPool1d(output_size=output_size)
        return {"tensor": pool(tensor)}
