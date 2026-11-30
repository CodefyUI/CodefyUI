"""Shared ports, params and dim handling for the reduction nodes (Sum, Max ...).

``dim`` is spelled exactly as the Mean node spells it: a string of
comma-separated ints, blank for every element, with ``keepdim`` beside it.
"""

from typing import Any

from ...core.node_base import DataType, ParamDefinition, ParamType, PortDefinition


def reduce_inputs() -> list[PortDefinition]:
    return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]


def dim_params(verb: str) -> list[ParamDefinition]:
    return [
        ParamDefinition(
            name="dim",
            param_type=ParamType.STRING,
            default="-1",
            description=f"Dimension(s) to reduce as comma-separated ints (e.g. '-1' or '2,3'); blank {verb} every element",
        ),
        ParamDefinition(name="keepdim", param_type=ParamType.BOOL, default=False, description="Whether to keep the reduced dimension"),
    ]


def read_dims(params: dict[str, Any], *, node: str) -> tuple[tuple[int, ...] | None, bool]:
    from ...core.param_values import bool_param, parse_int_sequence

    dims = parse_int_sequence(params.get("dim", "-1"), name="dim", node=node)
    keepdim = bool_param(params, "keepdim", node=node, default=False)
    return (tuple(dims) if dims is not None else None), keepdim


def check_dims(tensor: Any, dims: tuple[int, ...] | None, *, node: str) -> None:
    if dims is None:
        return
    nd = max(tensor.dim(), 1)
    seen: dict[int, int] = {}
    for d in dims:
        if not -nd <= d < nd:
            raise ValueError(
                f"{node}: dim {d} is out of range for a tensor with {tensor.dim()} "
                f"dimension(s) (shape {tuple(tensor.shape)}).")
        if d % nd in seen:
            # torch refuses a repeated dim; refuse it the same way for every
            # node, including -1 and its positive twin.
            raise ValueError(
                f"{node}: dim {seen[d % nd]} and dim {d} name the same dimension; list each dim once.")
        seen[d % nd] = d


def all_dims(tensor: Any, dims: tuple[int, ...] | None) -> tuple[int, ...]:
    return tuple(range(tensor.dim())) if dims is None else dims


def to_float(tensor: Any) -> Any:
    """Promote integer and bool tensors to float32, as Mean does."""
    import torch

    if tensor.is_floating_point() or tensor.is_complex():
        return tensor
    return tensor.to(torch.float32)
