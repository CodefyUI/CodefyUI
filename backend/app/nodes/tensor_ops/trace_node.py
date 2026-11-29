from typing import Any

from ...core.node_base import BaseNode, DataType, PortDefinition
from ._linalg_common import require_matrix


class TraceNode(BaseNode):
    NODE_NAME = "Trace"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Sum of the main diagonal of a matrix or batch"
    DETAILS = (
        "Sums the diagonal of the last two dimensions, as "
        "`torch.diagonal(x, dim1=-2, dim2=-1).sum(-1)`: (..., m, n) gives "
        "(...). For a single 2-D matrix this equals `torch.trace`, which "
        "itself does not batch."
    )
    KEYWORDS: tuple[str, ...] = ("torch.trace", "trace", "diagonal sum", "跡", "矩陣的跡")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Matrix (..., m, n)")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Trace (...)")]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        x = require_matrix(inputs["tensor"], node="Trace", port="tensor")
        return {"tensor": torch.diagonal(x, dim1=-2, dim2=-1).sum(-1)}
