from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import require_tensor

_OPS = ["fft", "ifft", "rfft", "irfft"]
_NORMS = ["backward", "ortho", "forward"]


class FFTNode(BaseNode):
    NODE_NAME = "FFT"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Discrete Fourier transform along one dimension"
    DETAILS = (
        "Wraps `torch.fft.fft`, `ifft`, `rfft` or `irfft` along `dim`. Complex "
        "values are split over ports: the input is `tensor` (real part) plus "
        "the optional `imag` port, and the output is `real`, `imag` and "
        "`magnitude` (the absolute value), all real tensors. rfft of n real "
        "samples gives n // 2 + 1 frequencies; irfft turns those back into "
        "`n` real samples (blank n = 2 * (m - 1)). `n` pads or trims the "
        "input first. `norm`: backward scales the inverse by 1/n, ortho both "
        "ways by 1/sqrt(n), forward the forward transform by 1/n."
    )
    KEYWORDS: tuple[str, ...] = (
        "torch.fft.fft", "torch.fft.ifft", "torch.fft.rfft", "torch.fft.irfft", "torch.fft", "fft", "ifft",
        "rfft", "irfft", "fourier", "fourier transform", "spectrum", "frequency", "傅立葉轉換", "快速傅立葉轉換", "頻譜",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Signal (real part, or a complex tensor)"),
            PortDefinition(name="imag", data_type=DataType.TENSOR, description="Imaginary part, same shape (optional)", optional=True),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="real", data_type=DataType.TENSOR, description="Real part of the result"),
            PortDefinition(name="imag", data_type=DataType.TENSOR, description="Imaginary part of the result (zeros for irfft)"),
            PortDefinition(name="magnitude", data_type=DataType.TENSOR, description="Absolute value of the result"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="op", param_type=ParamType.SELECT, default="fft", options=_OPS,
                            description="fft / ifft: complex to complex; rfft: real to half spectrum; irfft: half spectrum to real"),
            ParamDefinition(name="dim", param_type=ParamType.INT, default=-1, description="Dimension to transform"),
            ParamDefinition(name="n", param_type=ParamType.STRING, default="",
                            description="Signal length: pad or trim the input to n (blank = keep; for irfft the output length)"),
            ParamDefinition(name="norm", param_type=ParamType.SELECT, default="backward", options=_NORMS,
                            description="Where the 1/n scaling goes"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ...core.param_values import int_param, is_blank

        node = "FFT"
        x = require_tensor(inputs["tensor"], node=node, port="tensor")
        imag = inputs.get("imag")
        op = str(params.get("op") or "fft")
        if op not in _OPS:
            raise ValueError(f"{node}: op must be one of {', '.join(_OPS)}, got {op!r}.")
        norm = str(params.get("norm") or "backward")
        if norm not in _NORMS:
            raise ValueError(f"{node}: norm must be one of {', '.join(_NORMS)}, got {norm!r}.")
        dim = int_param(params, "dim", node=node, default=-1)
        if x.dim() == 0 or not -x.dim() <= dim < x.dim():
            raise ValueError(f"{node}: dim {dim} is out of range for a tensor of shape {tuple(x.shape)}.")
        n = None if is_blank(params.get("n")) else int_param(params, "n", node=node, default=0, min_value=1)

        if not (x.is_floating_point() or x.is_complex()):
            x = x.float()
        if imag is not None:
            imag = require_tensor(imag, node=node, port="imag")
            if x.is_complex():
                raise ValueError(f"{node}: tensor is already complex; leave imag unconnected.")
            if tuple(imag.shape) != tuple(x.shape):
                raise ValueError(
                    f"{node}: imag {tuple(imag.shape)} must have the same shape as tensor {tuple(x.shape)}.")
            x = torch.complex(x, imag.to(x.dtype))
        if op == "rfft" and x.is_complex():
            raise ValueError(f"{node}: rfft takes a real signal; use op = fft for complex input.")

        fn = getattr(torch.fft, op)
        y = fn(x, n=n, dim=dim, norm=norm)
        if y.is_complex():
            return {"real": y.real.contiguous(), "imag": y.imag.contiguous(), "magnitude": y.abs()}
        return {"real": y, "imag": torch.zeros_like(y), "magnitude": y.abs()}
