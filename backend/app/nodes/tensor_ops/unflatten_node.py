from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ...core.param_values import int_param
from ._shape_args import check_dim, parse_int_list


class UnflattenNode(BaseNode):
    NODE_NAME = "Unflatten"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Split one dim into several, e.g. 784 into 28,28"
    DETAILS = (
        "Wraps `torch.unflatten(tensor, dim, sizes)`, the inverse of Flatten. The "
        "product of `sizes` must equal the size of `dim`; one entry may be -1 to be "
        "worked out. Example: (B, 784) with dim=1, sizes=1,28,28 gives (B, 1, 28, 28). "
        "Typical use: splitting attention heads, (B, T, C) to (B, T, heads, C/heads)."
    )
    KEYWORDS: tuple[str, ...] = ("torch.unflatten", "unflatten", "nn.Unflatten", "split heads", "view", "展開維度")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Tensor with dim split")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="dim", param_type=ParamType.INT, default=1, description="Dimension to split"),
            ParamDefinition(name="sizes", param_type=ParamType.STRING, default="1,28,28", description="New sizes, comma-separated; one may be -1"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import math

        tensor = inputs["tensor"]
        if tensor.dim() == 0:
            raise ValueError("Unflatten: the tensor is a scalar (0 dims), so it has no dim to split.")
        dim = check_dim(tensor, int_param(params, "dim", node="Unflatten", default=1), node="Unflatten")
        raw = params.get("sizes", "1,28,28")
        sizes = parse_int_list(raw, node="Unflatten", param="sizes")
        have = tensor.shape[dim]
        if sizes.count(-1) > 1 or any(s < -1 for s in sizes):
            raise ValueError(f"Unflatten: sizes may hold at most one -1 and no other negatives, got {raw!r}.")
        known = math.prod(s for s in sizes if s != -1)
        if (-1 not in sizes and known != have) or (-1 in sizes and (known == 0 or have % known)):
            raise ValueError(
                f"Unflatten: sizes {raw!r} do not multiply to {have}, the size of dim {dim} "
                f"(shape {tuple(tensor.shape)})."
            )
        return {"tensor": tensor.unflatten(dim, sizes)}
