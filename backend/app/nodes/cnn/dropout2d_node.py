from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


class Dropout2dNode(BaseNode):
    NODE_NAME = "Dropout2d"
    CATEGORY = "CNN"
    DESCRIPTION = "Zeros whole channels at random, scaling the rest up"
    DETAILS = (
        "Backed by nn.Dropout2d (spatial dropout): each channel of a (N, C, H, W) "
        "or (C, H, W) input is zeroed as a whole with probability p and the kept "
        "channels are scaled by $1/(1-p)$. As a standalone node it is rebuilt in "
        "training mode on every run; inside SequentialModel it follows the "
        "model's train/eval state. A 3-D input also differs: this node reads "
        "it as one (C, H, W) image, while the SequentialModel layer gets a "
        "batch and reads it as (N, C, L), zeroing one length-L row per sample "
        "and channel (torch warns)."
    )
    KEYWORDS: tuple[str, ...] = (
        "nn.Dropout2d", "dropout2d", "F.dropout2d", "spatial dropout",
        "channel dropout", "通道丟棄", "空間 Dropout",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor (N, C, H, W)"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Tensor with whole channels dropped"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(
                name="p",
                param_type=ParamType.FLOAT,
                default=0.5,
                description="Probability of a channel to be zeroed",
                min_value=0.0,
                max_value=1.0,
            ),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch
        import torch.nn as nn

        from ...core.param_values import float_param

        node = "Dropout2d"
        tensor = inputs["tensor"]
        p = float_param(params, "p", node=node, default=0.5, min_value=0.0, max_value=1.0)
        if isinstance(tensor, torch.Tensor) and tensor.dim() not in (3, 4):
            raise ValueError(
                f"{node}: the input must be (C, H, W) or (N, C, H, W), got "
                f"shape {tuple(tensor.shape)}. For a (N, C, L) sequence use "
                f"Dropout instead."
            )
        dropout = nn.Dropout2d(p=p)
        if isinstance(tensor, torch.Tensor) and tensor.dim() == 3:
            # torch reads a 3-D input as (N, C, L) and drops rows, with a
            # warning; a (C, H, W) image should lose whole channels.
            return {"tensor": dropout(tensor.unsqueeze(0)).squeeze(0)}
        return {"tensor": dropout(tensor)}
