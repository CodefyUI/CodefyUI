"""Shared parsing and checks for the indexing and shape nodes.

Each helper turns a typed param into Python values or raises a ValueError
that names the node and the param, so a learner never sees a raw torch
traceback for a typo.
"""

from __future__ import annotations

from typing import Any


def parse_int_list(raw: Any, *, node: str, param: str, allow_empty: bool = False) -> list[int]:
    """``"1,0"``, ``"1, 0"``, ``"(1, 0)"``, ``"[1,0]"`` and ``"1 0"`` as ``[1, 0]``."""
    if isinstance(raw, (list, tuple)):
        parts = [str(p) for p in raw]
    else:
        parts = str(raw if raw is not None else "").strip().strip("()[]").replace(",", " ").split()
    try:
        values = [int(p) for p in parts]
    except ValueError:
        raise ValueError(
            f"{node}: {param} must be integers separated by commas, like '1,0'; got {raw!r}."
        ) from None
    if not values and not allow_empty:
        raise ValueError(f"{node}: {param} is empty; give at least one integer, like '0'.")
    return values


#: The most one node may allocate for a tensor whose size a param sets
#: (a shape, a repeat count, a class count, a pad amount). A typo such as
#: an extra zero would otherwise ask the allocator for tens of gigabytes,
#: which either fails slowly or makes the whole machine swap.
MAX_NEW_BYTES = 4 * 1024**3


def check_new_size(numel: int, element_size: int, *, node: str, what: str) -> None:
    """Refuse a new tensor of *numel* elements above :data:`MAX_NEW_BYTES`."""
    nbytes = numel * element_size
    if nbytes > MAX_NEW_BYTES:
        raise ValueError(
            f"{node}: {what} would create {numel:,} values ({nbytes / 1024**3:,.1f} GB); "
            f"one node may create at most {MAX_NEW_BYTES // 1024**3} GB. Check the numbers "
            f"for a typo, or make the tensor smaller."
        )


def check_dim(tensor: Any, dim: int, *, node: str, param: str = "dim") -> int:
    """*dim* normalised to ``0..ndim-1``; negative counts from the end."""
    ndim = max(tensor.dim(), 1)
    if not -ndim <= dim < ndim:
        raise ValueError(
            f"{node}: {param}={dim} is out of range for a tensor with {tensor.dim()} dims "
            f"{tuple(tensor.shape)}; use 0..{ndim - 1}, or -1 for the last dim."
        )
    return dim % ndim


def index_tensor(inputs: dict[str, Any], params: dict[str, Any], *, node: str,
                 port: str = "index", param: str = "indices") -> Any:
    """The integer index tensor from the *port* input, else from the *param* list."""
    import torch

    index = inputs.get(port)
    if index is None:
        raw = params.get(param, "")
        if raw is None or str(raw).strip() == "":
            raise ValueError(
                f"{node}: connect an integer tensor to '{port}' or type indices in "
                f"'{param}', like '0,2'."
            )
        return torch.tensor(parse_int_list(raw, node=node, param=param), dtype=torch.long)
    if not isinstance(index, torch.Tensor):
        index = torch.as_tensor(index)
    if index.is_floating_point() or index.is_complex() or index.dtype == torch.bool:
        raise ValueError(
            f"{node}: '{port}' must be an integer tensor (int64), got dtype {index.dtype}; "
            f"use a Cast node to int64 first."
        )
    return index.long()
