from typing import Any

from ...core.node_base import BaseNode, DataType, PortDefinition


class UniqueNode(BaseNode):
    NODE_NAME = "Unique"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "The distinct values of a tensor, sorted, with counts"
    DETAILS = (
        "Wraps `torch.unique(tensor, sorted=True, return_inverse=True, "
        "return_counts=True)` over the flattened tensor. `values` is 1-D and sorted; "
        "`counts[i]` is how often `values[i]` occurs; `inverse` has the input's shape "
        "and gives each entry's position in `values`, so `values[inverse]` rebuilds "
        "the input. Not differentiable."
    )
    KEYWORDS: tuple[str, ...] = ("torch.unique", "unique", "distinct", "np.unique", "value counts", "去重", "唯一值")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="values", data_type=DataType.TENSOR, description="Distinct values, sorted"),
            PortDefinition(name="counts", data_type=DataType.TENSOR, description="How often each occurs"),
            PortDefinition(name="inverse", data_type=DataType.TENSOR, description="Index into values for every input entry"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        values, inverse, counts = torch.unique(
            inputs["tensor"].detach(), sorted=True, return_inverse=True, return_counts=True)
        return {"values": values, "counts": counts, "inverse": inverse}
