from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._shape_args import check_dim, parse_int_list


class RollNode(BaseNode):
    NODE_NAME = "Roll"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Shift entries along dims, wrapping around the end"
    DETAILS = (
        "Wraps `torch.roll(tensor, shifts, dims)`. The shape is unchanged; entries "
        "pushed past the end reappear at the start. `shifts` and `dims` are "
        "comma-separated lists of the same length (one shift per dim). Leave `dims` "
        "empty to roll the flattened tensor and restore its shape."
    )
    KEYWORDS: tuple[str, ...] = ("torch.roll", "roll", "shift", "circular shift", "cyclic", "循環移位", "平移")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Rolled tensor")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="shifts", param_type=ParamType.STRING, default="1", description="Shift per dim, comma-separated (negative shifts left)"),
            ParamDefinition(name="dims", param_type=ParamType.STRING, default="-1", description="Dims to roll, comma-separated; empty rolls the flattened tensor"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        tensor = inputs["tensor"]
        shifts = parse_int_list(params.get("shifts", "1"), node="Roll", param="shifts")
        dims = [check_dim(tensor, d, node="Roll", param="dims")
                for d in parse_int_list(params.get("dims", "-1"), node="Roll", param="dims", allow_empty=True)]
        if not dims:
            if len(shifts) != 1:
                raise ValueError("Roll: with dims empty, give exactly one shift.")
            return {"tensor": tensor.roll(shifts[0])}
        if len(shifts) != len(dims):
            raise ValueError(
                f"Roll: shifts has {len(shifts)} entries but dims has {len(dims)}; give one shift per dim."
            )
        return {"tensor": tensor.roll(shifts, dims)}
