from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ...core.param_values import float_param
from ._shape_args import check_new_size, parse_int_list

_MODES = ["constant", "reflect", "replicate", "circular"]


class PadNode(BaseNode):
    NODE_NAME = "Pad"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Add padding around the last dims of a tensor"
    DETAILS = (
        "Wraps `torch.nn.functional.pad(tensor, pad, mode, value)`. `pad` lists "
        "amounts in pairs starting from the LAST dim: `1,1` pads the last dim by 1 "
        "on each side, `1,1,2,2` also pads the dim before it by 2. Shape rule: each "
        "padded dim grows by left + right. `constant` fills with `value`; `reflect` "
        "mirrors without repeating the edge and needs each pad smaller than that "
        "dim; `replicate` repeats the edge; `circular` wraps around. A negative "
        "amount crops instead. The three non-constant modes pad at most the last 3 "
        "dims of a tensor that has one or two more dims than the dims padded (a "
        "batch / channel in front); reflect and replicate do not take bool tensors."
    )
    KEYWORDS: tuple[str, ...] = (
        "F.pad", "torch.nn.functional.pad", "pad", "padding", "nn.ZeroPad2d",
        "nn.ReflectionPad2d", "nn.ReplicationPad2d", "nn.ConstantPad2d", "填充", "補零",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Padded tensor")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="pad", param_type=ParamType.STRING, default="1,1", description="Pad amounts in (left, right) pairs from the last dim, e.g. '1,1,2,2'"),
            ParamDefinition(name="mode", param_type=ParamType.SELECT, default="constant", options=_MODES, description="How to fill the padding"),
            ParamDefinition(name="value", param_type=ParamType.FLOAT, default=0.0, description="Fill value for constant mode"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import math

        import torch.nn.functional as F

        tensor = inputs["tensor"]
        raw = params.get("pad", "1,1")
        pad = parse_int_list(raw, node="Pad", param="pad")
        mode = str(params.get("mode", "constant"))
        if mode not in _MODES:
            raise ValueError(f"Pad: mode must be one of {', '.join(_MODES)}, got {mode!r}.")
        if len(pad) % 2:
            raise ValueError(f"Pad: pad needs (left, right) pairs, so an even count; got {len(pad)} in {raw!r}.")
        n = len(pad) // 2
        if n > tensor.dim():
            raise ValueError(f"Pad: pad covers {n} dims but the tensor has only {tensor.dim()} {tuple(tensor.shape)}.")
        out_shape = list(tensor.shape)
        for i in range(n):
            out_shape[-1 - i] += pad[2 * i] + pad[2 * i + 1]
        check_new_size(math.prod(max(d, 0) for d in out_shape), tensor.element_size(),
                       node="Pad", what=f"pad {raw!r} on shape {tuple(tensor.shape)}")
        if mode == "constant":
            value = float_param(params, "value", node="Pad", default=0.0)
            return {"tensor": F.pad(tensor, pad, mode="constant", value=value)}
        if n > 3 or tensor.dim() not in (n + 1, n + 2):
            raise ValueError(
                f"Pad: {mode} mode pads 1 to 3 trailing dims of a tensor with one or two "
                f"more dims in front (e.g. (N, C, H, W) with 4 pad values); got {n} padded "
                f"dims for shape {tuple(tensor.shape)}."
            )
        if mode == "reflect":
            for i in range(n):
                size = tensor.shape[-1 - i]
                left, right = pad[2 * i], pad[2 * i + 1]
                if left >= size or right >= size:
                    raise ValueError(
                        f"Pad: reflect padding must be smaller than the dim it pads; dim "
                        f"{tensor.dim() - 1 - i} has size {size} but pad is ({left}, {right}). "
                        f"Use replicate or circular, or a smaller pad."
                    )
        if mode == "circular":
            for i in range(n):
                size = tensor.shape[-1 - i]
                if max(pad[2 * i], pad[2 * i + 1]) > size:
                    raise ValueError(
                        f"Pad: circular padding can be at most the dim's size; dim "
                        f"{tensor.dim() - 1 - i} has size {size}, pad is ({pad[2 * i]}, {pad[2 * i + 1]})."
                    )
        try:
            return {"tensor": F.pad(tensor, pad, mode=mode)}
        except (RuntimeError, NotImplementedError) as exc:
            # e.g. reflect / replicate have no kernel for bool, or a negative
            # pad leaves nothing of a dim.
            raise ValueError(
                f"Pad: {mode} padding of a {tensor.dtype} tensor {tuple(tensor.shape)} with pad "
                f"{raw!r} failed: {exc}") from exc
