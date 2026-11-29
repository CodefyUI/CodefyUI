from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import on_cpu_if_mps, require_float

_ORDS = ["2", "1", "inf", "-inf", "0", "fro", "nuc", "custom"]


class NormNode(BaseNode):
    NODE_NAME = "Norm"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Length of a vector or size of a matrix"
    DETAILS = (
        "Wraps `torch.linalg.vector_norm` (kind = vector) or "
        "`torch.linalg.matrix_norm` (kind = matrix). A vector norm over `dim` "
        "removes those dimensions (kept as size 1 with keepdim); blank dim "
        "means every element. A matrix norm reduces the last two dimensions, "
        "or the two named in dim. `fro` and `nuc` are matrix-only, `0` "
        "(count of non-zeros) is vector-only. The 2-norm of an all-zero "
        "vector has gradient 0, not NaN."
    )
    KEYWORDS: tuple[str, ...] = (
        "torch.norm", "torch.linalg.norm", "torch.linalg.vector_norm", "torch.linalg.matrix_norm",
        "norm", "l2 norm", "l1 norm", "frobenius", "nuclear norm", "magnitude", "length", "範數", "向量長度",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Norm values")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="kind", param_type=ParamType.SELECT, default="vector", options=["vector", "matrix"],
                            description="vector: norm of the elements over dim; matrix: norm of 2-D slices"),
            ParamDefinition(name="ord", param_type=ParamType.SELECT, default="2", options=_ORDS,
                            description="Order of the norm (custom uses custom_ord)"),
            ParamDefinition(name="custom_ord", param_type=ParamType.FLOAT, default=3.0,
                            description="The p of a vector p-norm when ord is custom"),
            ParamDefinition(name="dim", param_type=ParamType.STRING, default="",
                            description="Dimensions to reduce (comma-separated); blank = all (vector) or last two (matrix)"),
            ParamDefinition(name="keepdim", param_type=ParamType.BOOL, default=False,
                            description="Keep the reduced dimensions as size 1"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ...core.param_values import bool_param, float_param, parse_int_sequence

        x = require_float(inputs["tensor"], node="Norm", port="tensor")
        kind = str(params.get("kind") or "vector")
        if kind not in ("vector", "matrix"):
            raise ValueError(f"Norm: kind must be 'vector' or 'matrix', got {kind!r}.")
        raw_ord = str(params.get("ord") if params.get("ord") is not None else "2").strip()
        keepdim = bool_param(params, "keepdim", node="Norm", default=False)
        dims = parse_int_sequence(params.get("dim"), name="dim", node="Norm")
        for d in dims or ():
            if not -x.dim() <= d < x.dim():
                raise ValueError(f"Norm: dim {d} is out of range for a tensor of shape {tuple(x.shape)}.")

        if raw_ord == "custom":
            if kind == "matrix":
                raise ValueError("Norm: ord=custom is for vector norms; a matrix norm takes 1, 2, inf, -inf, fro or nuc.")
            ord_value: Any = float_param(params, "custom_ord", node="Norm", default=3.0)
        elif raw_ord in ("fro", "nuc"):
            if kind == "vector":
                raise ValueError(f"Norm: ord={raw_ord} is a matrix norm; set kind to matrix.")
            ord_value = raw_ord
        elif raw_ord in ("inf", "-inf", "0", "1", "2"):
            ord_value = float(raw_ord)
            if kind == "matrix" and raw_ord == "0":
                raise ValueError("Norm: ord=0 (count of non-zeros) is a vector norm; set kind to vector.")
        else:
            raise ValueError(f"Norm: ord must be one of {', '.join(_ORDS)}, got {raw_ord!r}.")

        if kind == "vector":
            dim_arg = tuple(dims) if dims else None
            return {"tensor": torch.linalg.vector_norm(x, ord=ord_value, dim=dim_arg, keepdim=keepdim)}

        if x.dim() < 2:
            raise ValueError(f"Norm: a matrix norm needs at least 2 dimensions, got shape {tuple(x.shape)}.")
        if dims is not None and len(dims) != 2:
            raise ValueError(f"Norm: a matrix norm reduces exactly two dimensions; dim lists {len(dims)}.")
        dim_pair = tuple(dims) if dims else (-2, -1)
        return {"tensor": on_cpu_if_mps(
            lambda t: torch.linalg.matrix_norm(t, ord=ord_value, dim=dim_pair, keepdim=keepdim), x)}
