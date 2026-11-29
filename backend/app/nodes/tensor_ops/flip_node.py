from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._shape_args import check_dim, parse_int_list


class FlipNode(BaseNode):
    NODE_NAME = "Flip"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Reverse the order of entries along the given dims"
    DETAILS = (
        "Wraps `torch.flip(tensor, dims)`. The shape is unchanged. `dims=-1` on an "
        "image (C, H, W) is a horizontal flip, `-2` a vertical one. Unlike numpy, "
        "torch copies the data rather than returning a view."
    )
    KEYWORDS: tuple[str, ...] = (
        "torch.flip", "flip", "reverse", "fliplr", "flipud", "mirror", "x[::-1]", "翻轉", "反轉",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Flipped tensor")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="dims", param_type=ParamType.STRING, default="-1", description="Dims to reverse, comma-separated (e.g. '-1' or '0,1')"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        tensor = inputs["tensor"]
        dims = [check_dim(tensor, d, node="Flip", param="dims")
                for d in parse_int_list(params.get("dims", "-1"), node="Flip", param="dims")]
        if len(set(dims)) != len(dims):
            raise ValueError(f"Flip: dims lists the same dim twice: {params.get('dims')!r}.")
        return {"tensor": tensor.flip(dims)}
