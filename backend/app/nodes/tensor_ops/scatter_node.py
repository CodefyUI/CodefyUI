from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ...core.param_values import int_param
from ._shape_args import check_dim, index_tensor
from .gather_node import _check_index_shape


class ScatterNode(BaseNode):
    NODE_NAME = "Scatter"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Write src values into a copy at index positions"
    DETAILS = (
        "Wraps `torch.scatter(tensor, dim, index, src)` (reduce `none`) and "
        "`torch.scatter_add` (reduce `add`), the inverse of Gather: for dim=1, "
        "`out[i][index[i][j]] = src[i][j]` (or `+=`). The input is not modified. "
        "Shape rule: the output has the tensor's shape; index and src have the "
        "same number of dims, and index is no larger than src (only the part of src "
        "the index covers is used). With `none` and a repeated index, which write "
        "wins is undefined, so the node refuses it when src needs a gradient; use "
        "`add` to sum them. A float src is not written into an integer tensor."
    )
    KEYWORDS: tuple[str, ...] = (
        "torch.scatter", "scatter", "scatter_add", "scatter_", "index_put", "分散", "散佈",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Tensor to write into (copied)"),
            PortDefinition(name="index", data_type=DataType.TENSOR, description="Integer tensor of target positions"),
            PortDefinition(name="src", data_type=DataType.TENSOR, description="Values to write"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Tensor with values written")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="dim", param_type=ParamType.INT, default=1, description="Dimension to scatter along"),
            ParamDefinition(name="reduce", param_type=ParamType.SELECT, default="none", options=["none", "add"], description="none overwrites, add sums into the existing values"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        tensor = inputs["tensor"]
        src = inputs["src"]
        dim = check_dim(tensor, int_param(params, "dim", node="Scatter", default=1), node="Scatter")
        index = index_tensor(inputs, {}, node="Scatter")
        _check_index_shape("Scatter", tensor, index, dim)
        if src.dim() != index.dim() or any(i > s for i, s in zip(index.shape, src.shape)):
            raise ValueError(
                f"Scatter: src {tuple(src.shape)} must have the index's dims and be at "
                f"least as large as index {tuple(index.shape)} on every dim."
            )
        reduce = str(params.get("reduce", "none"))
        if reduce not in ("none", "add"):
            raise ValueError(f"Scatter: reduce must be 'none' or 'add', got {reduce!r}.")
        lossy = (src.is_complex() and not tensor.is_complex()) or (
            (src.is_floating_point() or src.is_complex())
            and not (tensor.is_floating_point() or tensor.is_complex()))
        if lossy:
            raise ValueError(
                f"Scatter: src is {src.dtype} but the tensor is {tensor.dtype}; writing would "
                f"cut off the fractional part and the gradient. Cast one of them first.")
        # torch reads only src[:index.shape] in the forward pass, but its
        # backward needs src shaped like index; slicing keeps the values and
        # lets the gradient reach src.
        src = src[tuple(slice(0, n) for n in index.shape)]
        src = src.to(device=tensor.device, dtype=tensor.dtype)
        index = index.to(tensor.device)
        if reduce == "none" and src.requires_grad and torch.is_grad_enabled() and _has_duplicates(index, dim):
            raise ValueError(
                "Scatter: index writes two src values to the same position, and with reduce "
                "'none' only one of them lands in the output, yet both would get a gradient. "
                "Use reduce 'add', or make the indices along dim unique.")
        if reduce == "add":
            return {"tensor": tensor.scatter_add(dim, index, src)}
        return {"tensor": tensor.scatter(dim, index, src)}


def _has_duplicates(index: Any, dim: int) -> bool:
    """True when two entries of *index* along *dim* name the same position."""
    if index.dim() == 0 or index.shape[dim] < 2:
        return False
    ordered = index.sort(dim=dim).values
    n = ordered.shape[dim]
    return bool((ordered.narrow(dim, 1, n - 1) == ordered.narrow(dim, 0, n - 1)).any())
