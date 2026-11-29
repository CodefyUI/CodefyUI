from typing import Any

from ...core.node_base import BaseNode, DataType, PortDefinition


class CloneNode(BaseNode):
    NODE_NAME = "Clone"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Copy a tensor into new memory, keeping gradients"
    DETAILS = (
        "Wraps `tensor.clone(memory_format=torch.contiguous_format)`. The copy has the same shape, dtype, device and "
        "values but its own memory, so changing one never changes the other, and "
        "gradients still flow back to the input. Useful after views such as Expand, "
        "Slice or Transpose when the next step needs a separate, contiguous tensor."
    )
    KEYWORDS: tuple[str, ...] = ("clone", "tensor.clone", "copy", "deepcopy", "contiguous", "複製")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Independent copy")]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        return {"tensor": inputs["tensor"].clone(memory_format=torch.contiguous_format)}
