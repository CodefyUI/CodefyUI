from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import require_tensor


class TensordotNode(BaseNode):
    NODE_NAME = "Tensordot"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Sum products over chosen dimensions of two tensors"
    DETAILS = (
        "Wraps `torch.tensordot`. With `dims` = N, the last N dimensions of a "
        "contract with the first N of b, and the result has a's remaining "
        "dimensions followed by b's. With `dims_a` and `dims_b` (equal-length "
        "lists) those named dimensions contract instead; each pair must have "
        "the same size, or one of the two must be 1. dims = 1 on two matrices "
        "is a matrix product."
    )
    KEYWORDS: tuple[str, ...] = ("torch.tensordot", "tensordot", "tensor contraction", "contract", "np.tensordot", "張量縮併")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor_a", data_type=DataType.TENSOR, description="First tensor"),
            PortDefinition(name="tensor_b", data_type=DataType.TENSOR, description="Second tensor"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Contracted tensor")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="dims", param_type=ParamType.INT, default=1, min_value=0,
                            description="How many trailing dims of a meet leading dims of b (ignored when dims_a is set)"),
            ParamDefinition(name="dims_a", param_type=ParamType.STRING, default="",
                            description="Dimensions of a to contract, e.g. 1,2"),
            ParamDefinition(name="dims_b", param_type=ParamType.STRING, default="",
                            description="Dimensions of b to contract, same count as dims_a, e.g. 0,1"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ...core.param_values import int_param, parse_int_sequence

        node = "Tensordot"
        a = require_tensor(inputs["tensor_a"], node=node, port="tensor_a")
        b = require_tensor(inputs["tensor_b"], node=node, port="tensor_b")
        if a.dtype != b.dtype:
            dtype = torch.promote_types(a.dtype, b.dtype)
            a, b = a.to(dtype), b.to(dtype)
        da = parse_int_sequence(params.get("dims_a"), name="dims_a", node=node)
        db = parse_int_sequence(params.get("dims_b"), name="dims_b", node=node)
        if da is not None or db is not None:
            if da is None or db is None or len(da) != len(db):
                raise ValueError(f"{node}: dims_a and dims_b must list the same number of dimensions, got {da} and {db}.")
            for name, t, ds in (("dims_a", a, da), ("dims_b", b, db)):
                for d in ds:
                    if not -t.dim() <= d < t.dim():
                        raise ValueError(f"{node}: {name} has {d}, out of range for shape {tuple(t.shape)}.")
            for x, y in zip(da, db):
                if a.shape[x] != b.shape[y] and 1 not in (a.shape[x], b.shape[y]):
                    raise ValueError(
                        f"{node}: dim {x} of tensor_a {tuple(a.shape)} has size {a.shape[x]} but dim {y} "
                        f"of tensor_b {tuple(b.shape)} has size {b.shape[y]}.")
            return {"tensor": torch.tensordot(a, b, dims=(list(da), list(db)))}
        n = int_param(params, "dims", node=node, default=1, min_value=0)
        # torch broadcasts a contracted dimension of size 1 against any size.
        if n > a.dim() or n > b.dim() or any(
                x != y and 1 not in (x, y) for x, y in zip(a.shape[a.dim() - n:], b.shape[:n])):
            raise ValueError(
                f"{node}: dims={n} needs the last {n} dims of tensor_a {tuple(a.shape)} to equal (or be 1 against) the "
                f"first {n} dims of tensor_b {tuple(b.shape)}.")
        return {"tensor": torch.tensordot(a, b, dims=n)}
