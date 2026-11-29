"""Shared helpers for the linear-algebra nodes (no node classes here).

``on_cpu_if_mps`` runs a ``torch.linalg`` call on the CPU when an input is
on MPS (several decompositions are not implemented there) and moves the
results back, so a Mac run degrades instead of failing. ``linalg_error``
turns ``torch.linalg.LinAlgError`` into a sentence that names the node and
the input shape.
"""

from __future__ import annotations

from typing import Any, Callable


def require_tensor(value: Any, *, node: str, port: str) -> Any:
    import torch

    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{node}: {port} must be a tensor, got {type(value).__name__}.")
    return value


def require_float(value: Any, *, node: str, port: str) -> Any:
    tensor = require_tensor(value, node=node, port=port)
    if not (tensor.is_floating_point() or tensor.is_complex()):
        return tensor.float()
    return tensor


def require_matrix(value: Any, *, node: str, port: str, square: bool = False) -> Any:
    tensor = require_float(value, node=node, port=port)
    shape = tuple(tensor.shape)
    if tensor.dim() < 2:
        raise ValueError(
            f"{node}: {port} must have at least 2 dimensions (a matrix or a batch "
            f"of matrices), got shape {shape}.")
    if square and shape[-1] != shape[-2]:
        raise ValueError(
            f"{node}: {port} must be square in its last two dimensions, got shape "
            f"{shape} ({shape[-2]} x {shape[-1]}).")
    return tensor


def on_cpu_if_mps(fn: Callable[..., Any], *tensors: Any) -> Any:
    """``fn(*tensors)``, computed on the CPU when any input lives on MPS."""
    import torch

    devices = {t.device for t in tensors if isinstance(t, torch.Tensor)}
    mps = next((d for d in devices if d.type == "mps"), None)
    if mps is None:
        return fn(*tensors)
    result = fn(*(t.cpu() if isinstance(t, torch.Tensor) else t for t in tensors))
    if isinstance(result, torch.Tensor):
        return result.to(mps)
    return tuple(r.to(mps) if isinstance(r, torch.Tensor) else r for r in result)


def run_linalg(fn: Callable[..., Any], *tensors: Any, node: str, what: str) -> Any:
    """Run *fn* and translate a LinAlgError into a message about the input."""
    import torch

    try:
        return on_cpu_if_mps(fn, *tensors)
    except torch.linalg.LinAlgError as exc:
        shapes = ", ".join(str(tuple(t.shape)) for t in tensors if isinstance(t, torch.Tensor))
        raise ValueError(
            f"{node}: {what} (input shape {shapes}). torch said: {exc}") from exc
