"""Shared plumbing for the two-tensor element-wise nodes (Subtract, Divide ...).

Each node is still its own class and file, so a student finds it by name;
this module only holds the ports and the input check they all share.
"""

from typing import Any

from ...core.node_base import DataType, PortDefinition


def binary_inputs() -> list[PortDefinition]:
    return [
        PortDefinition(name="tensor_a", data_type=DataType.TENSOR, description="First tensor"),
        PortDefinition(name="tensor_b", data_type=DataType.TENSOR, description="Second tensor"),
    ]


def binary_output(description: str) -> list[PortDefinition]:
    return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description=description)]


def as_tensor(value: Any, *, name: str, node: str) -> Any:
    """Return *value* as a tensor, or raise a message naming the port."""
    import torch

    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, bool | int | float):
        return torch.as_tensor(value)
    raise ValueError(f"{node}: {name} must be a tensor, got {type(value).__name__}.")


def broadcast_call(fn: Any, a: Any, b: Any, *, node: str) -> Any:
    """Call *fn(a, b)*, turning torch's broadcast error into a clear message."""
    try:
        return fn(a, b)
    except RuntimeError as exc:
        if "must match the size" in str(exc) or "broadcast" in str(exc):
            raise ValueError(
                f"{node}: tensor_a {tuple(a.shape)} and tensor_b {tuple(b.shape)} "
                "cannot be broadcast together.") from exc
        raise
