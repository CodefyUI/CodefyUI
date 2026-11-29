from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import require_tensor


class DiagonalNode(BaseNode):
    NODE_NAME = "Diagonal"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Read a matrix diagonal, or build one from a vector"
    DETAILS = (
        "mode = extract wraps `torch.diagonal(x, offset, dim1=-2, dim2=-1)`: "
        "(..., m, n) gives (..., k), the diagonal `offset` steps above the "
        "main one (below when negative). mode = build wraps `torch.diag_embed`: "
        "(..., k) gives (..., k + |offset|, k + |offset|) with the vector on "
        "that diagonal and zeros elsewhere."
    )
    KEYWORDS: tuple[str, ...] = ("torch.diagonal", "torch.diag", "torch.diag_embed", "diag", "diagonal", "diagonal matrix", "對角線", "對角矩陣")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Matrix (extract) or vector (build)")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Diagonal values or diagonal matrix")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="mode", param_type=ParamType.SELECT, default="extract", options=["extract", "build"],
                            description="extract: read the diagonal of a matrix; build: put a vector on a diagonal"),
            ParamDefinition(name="offset", param_type=ParamType.INT, default=0,
                            description="Which diagonal: 0 main, positive above, negative below"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ...core.param_values import int_param

        mode = str(params.get("mode") or "extract")
        if mode not in ("extract", "build"):
            raise ValueError(f"Diagonal: mode must be 'extract' or 'build', got {mode!r}.")
        offset = int_param(params, "offset", node="Diagonal", default=0)
        x = require_tensor(inputs["tensor"], node="Diagonal", port="tensor")
        if mode == "build":
            if x.dim() < 1:
                raise ValueError("Diagonal: build needs a vector (or a batch of vectors), got a 0-D tensor.")
            return {"tensor": torch.diag_embed(x, offset=offset)}
        if x.dim() < 2:
            raise ValueError(
                f"Diagonal: extract needs a matrix, got shape {tuple(x.shape)}; "
                "set mode to build to make a diagonal matrix from a vector.")
        return {"tensor": torch.diagonal(x, offset=offset, dim1=-2, dim2=-1)}
