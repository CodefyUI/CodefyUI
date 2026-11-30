from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import require_float

_MODES = ["nearest", "linear", "bilinear", "bicubic", "trilinear", "area", "nearest-exact"]
_RANK = {"linear": 3, "bilinear": 4, "bicubic": 4, "trilinear": 5}


class InterpolateNode(BaseNode):
    NODE_NAME = "Interpolate"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Resize the spatial dimensions to a size or by a factor"
    DETAILS = (
        "Wraps `torch.nn.functional.interpolate`. The input is (N, C, L), "
        "(N, C, H, W) or (N, C, D, H, W); only the dimensions after the first "
        "two are resized. Give either `size` (one integer per spatial "
        "dimension, or one for all) or `scale_factor`, not both. linear, "
        "bilinear, bicubic and trilinear need rank 3, 4, 4 and 5; "
        "`align_corners` applies only to those. Upsample is the fixed-factor "
        "version for diffusion models."
    )
    KEYWORDS: tuple[str, ...] = (
        "F.interpolate", "torch.nn.functional.interpolate", "interpolate", "resize", "rescale", "upsample",
        "downsample", "bilinear", "bicubic", "nearest", "nn.Upsample", "內插", "插值", "縮放",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input (N, C, ...spatial)")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Resized tensor")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="size", param_type=ParamType.STRING, default="",
                            description="Output spatial size, e.g. 64,64 (leave blank to use scale_factor)"),
            ParamDefinition(name="scale_factor", param_type=ParamType.FLOAT, default=2.0, min_value=0.0,
                            description="Multiplier for every spatial dimension (used when size is blank)"),
            ParamDefinition(name="mode", param_type=ParamType.SELECT, default="nearest", options=_MODES,
                            description="Resampling method"),
            ParamDefinition(name="align_corners", param_type=ParamType.BOOL, default=False,
                            description="Align the corner pixels of input and output (linear modes only)"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch.nn.functional as F

        from ...core.param_values import bool_param, float_param, parse_int_sequence

        x = require_float(inputs["tensor"], node="Interpolate", port="tensor")
        if x.dim() not in (3, 4, 5):
            raise ValueError(
                f"Interpolate: tensor must be (N, C, L), (N, C, H, W) or (N, C, D, H, W); got shape "
                f"{tuple(x.shape)}. Add batch and channel dimensions with Unsqueeze.")
        mode = str(params.get("mode") or "nearest")
        if mode not in _MODES:
            raise ValueError(f"Interpolate: mode must be one of {', '.join(_MODES)}, got {mode!r}.")
        if mode in _RANK and x.dim() != _RANK[mode]:
            raise ValueError(
                f"Interpolate: mode {mode} needs a {_RANK[mode]}-D input, got shape {tuple(x.shape)}.")
        spatial = x.dim() - 2
        size = parse_int_sequence(params.get("size"), name="size", node="Interpolate")
        kwargs: dict[str, Any] = {"mode": mode}
        if size is not None:
            if len(size) not in (1, spatial) or any(s <= 0 for s in size):
                raise ValueError(
                    f"Interpolate: size must be 1 or {spatial} positive integers for shape "
                    f"{tuple(x.shape)}, got {size}.")
            kwargs["size"] = size[0] if len(size) == 1 else tuple(size)
        else:
            scale = float_param(params, "scale_factor", node="Interpolate", default=2.0, min_value=0.0)
            if scale <= 0:
                raise ValueError("Interpolate: scale_factor must be greater than 0.")
            kwargs["scale_factor"] = scale
        if mode in _RANK:
            kwargs["align_corners"] = bool_param(params, "align_corners", node="Interpolate", default=False)
        return {"tensor": F.interpolate(x, **kwargs)}
