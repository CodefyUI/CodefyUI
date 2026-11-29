from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import require_float


class LpNormalizeNode(BaseNode):
    NODE_NAME = "LpNormalize"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Scale vectors along a dimension to unit length"
    DETAILS = (
        "Wraps `torch.nn.functional.normalize`: $x / \\max(\\|x\\|_p, \\epsilon)$ "
        "along `dim`; the shape is unchanged. p = 2 gives unit-length rows, "
        "as used before a cosine similarity. float16 and bfloat16 input is "
        "computed in float32 and cast back, because eps would round to 0 in "
        "float16; eps must be above 0. The dataset Normalize node is a "
        "different tool: it fits statistics on a table (zscore, minmax or "
        "unit_norm) and outputs them for reuse on another split."
    )
    KEYWORDS: tuple[str, ...] = (
        "F.normalize", "torch.nn.functional.normalize", "normalize", "l2 normalize", "unit vector",
        "unit length", "lp normalize", "向量正規化", "單位向量",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Same shape, unit p-norm along dim")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="p", param_type=ParamType.FLOAT, default=2.0, min_value=0.0,
                            description="Order of the norm (2 = Euclidean length)"),
            ParamDefinition(name="dim", param_type=ParamType.INT, default=-1, description="Dimension holding each vector"),
            ParamDefinition(name="eps", param_type=ParamType.FLOAT, default=1e-12, min_value=0.0,
                            description="Lower bound on the norm, above 0, so an all-zero vector stays zero instead of NaN"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch
        import torch.nn.functional as F

        from ...core.param_values import float_param, int_param

        x = require_float(inputs["tensor"], node="LpNormalize", port="tensor")
        p = float_param(params, "p", node="LpNormalize", default=2.0, min_value=0.0)
        dim = int_param(params, "dim", node="LpNormalize", default=-1)
        eps = float_param(params, "eps", node="LpNormalize", default=1e-12, min_value=0.0)
        if not eps > 0:
            raise ValueError(f"LpNormalize: eps must be above 0 (an all-zero vector would give NaN), got {eps}.")
        if x.dim() == 0 or not -x.dim() <= dim < x.dim():
            raise ValueError(f"LpNormalize: dim {dim} is out of range for a tensor of shape {tuple(x.shape)}.")
        if x.dtype in (torch.float16, torch.bfloat16):
            return {"tensor": F.normalize(x.float(), p=p, dim=dim, eps=eps).to(x.dtype)}
        return {"tensor": F.normalize(x, p=p, dim=dim, eps=eps)}
