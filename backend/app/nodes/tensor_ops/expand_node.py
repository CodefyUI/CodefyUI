from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._shape_args import parse_int_list


class ExpandNode(BaseNode):
    NODE_NAME = "Expand"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Broadcast size-1 dims to a larger size without copying"
    DETAILS = (
        "Wraps `tensor.expand(*sizes)`. Only dims of size 1 can grow; `-1` keeps a "
        "dim's size. `sizes` may list more dims than the tensor has: new dims are "
        "added in front. The result is a view, so writing to it is unsafe; use "
        "Repeat to get a real copy, or to tile a dim that is not size 1."
    )
    KEYWORDS: tuple[str, ...] = ("expand", "expand_as", "broadcast_to", "torch.broadcast_to", "broadcast", "擴展", "廣播")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Expanded view")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="sizes", param_type=ParamType.STRING, default="-1,4", description="Target size per dim, comma-separated; -1 keeps a dim"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        tensor = inputs["tensor"]
        raw = params.get("sizes", "-1,4")
        sizes = parse_int_list(raw, node="Expand", param="sizes")
        if len(sizes) < tensor.dim():
            raise ValueError(
                f"Expand: sizes {raw!r} has {len(sizes)} entries but the tensor has "
                f"{tensor.dim()} dims {tuple(tensor.shape)}; give at least one per dim."
            )
        lead = len(sizes) - tensor.dim()
        for i, want in enumerate(sizes):
            if i < lead:
                if want < 0:
                    raise ValueError(f"Expand: -1 is not allowed for a new leading dim (entry {i} of {raw!r}).")
                continue
            have = tensor.shape[i - lead]
            if want != -1 and want != have and have != 1:
                raise ValueError(
                    f"Expand: dim {i - lead} has size {have}, which is not 1, so it cannot "
                    f"become {want}; only size-1 dims can be expanded (use Repeat to tile it)."
                )
            if want < -1:
                raise ValueError(f"Expand: sizes entries must be >= 0 or -1, got {want}.")
        return {"tensor": tensor.expand(*sizes)}
