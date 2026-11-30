import math
from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._shape_args import check_new_size, parse_int_list


class RepeatNode(BaseNode):
    NODE_NAME = "Repeat"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Tile a tensor by repeating it along each dim"
    DETAILS = (
        "Wraps `tensor.repeat(*repeats)` (the same as `torch.tile`, but `repeats` "
        "must cover every dim). Shape rule: dim i becomes `size[i] * repeats[i]`; "
        "extra leading entries add new dims. The data is copied. For "
        "`repeat_interleave` (each element repeated in place) this is not the node."
    )
    KEYWORDS: tuple[str, ...] = ("repeat", "torch.tile", "tile", "np.tile", "copy along dim", "重複", "平鋪")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Repeated tensor")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="repeats", param_type=ParamType.STRING, default="1,2", description="Times to repeat each dim, comma-separated"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        tensor = inputs["tensor"]
        raw = params.get("repeats", "1,2")
        repeats = parse_int_list(raw, node="Repeat", param="repeats")
        if any(r < 0 for r in repeats):
            raise ValueError(f"Repeat: repeats must be 0 or more, got {raw!r}.")
        if len(repeats) < tensor.dim():
            raise ValueError(
                f"Repeat: repeats {raw!r} has {len(repeats)} entries but the tensor has "
                f"{tensor.dim()} dims {tuple(tensor.shape)}; give one per dim (1 keeps a dim)."
            )
        check_new_size(tensor.numel() * math.prod(repeats), tensor.element_size(),
                       node="Repeat", what=f"repeats {raw!r} on shape {tuple(tensor.shape)}")
        return {"tensor": tensor.repeat(*repeats)}
