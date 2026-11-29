from typing import Any

from ...core.device_utils import DEVICE_PARAM_DESCRIPTION, DEVICE_PARAM_OPTIONS
from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


class ToDeviceNode(BaseNode):
    NODE_NAME = "ToDevice"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Move a tensor to the CPU or a GPU"
    DETAILS = (
        "Wraps `tensor.to(device)`. `auto` means the device the run uses (the "
        "graph's device setting); `cpu`, `cuda` or `mps` pin it. A device this "
        "machine does not have is an error naming the ones it does have, rather "
        "than a silent fall back to the CPU. Values, shape and gradients carry over."
    )
    KEYWORDS: tuple[str, ...] = ("tensor.to", "to device", ".cuda()", ".cpu()", "cuda", "mps", "gpu", "device", "移動裝置", "轉到 GPU")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Tensor on the chosen device")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            # The shared vocabulary and text every node-level ``device`` param
            # declares, so the node API narrows it to this machine and adds
            # the per-card ``cuda:N`` forms (#135) like it does for the rest.
            # NOT ``advanced``, unlike the others: there the device is a side
            # setting, here it is the node's only param and its whole point,
            # and an advanced param is folded away behind a toggle.
            ParamDefinition(
                name="device",
                param_type=ParamType.SELECT,
                default="auto",
                options=list(DEVICE_PARAM_OPTIONS),
                description=DEVICE_PARAM_DESCRIPTION,
            ),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any], *, context: Any = None) -> dict[str, Any]:
        from ...core.device_utils import (
            context_device,
            cuda_device_count,
            get_available_devices,
            split_device,
        )

        tensor = inputs["tensor"]
        wanted = (str(params.get("device") or "auto")).strip().lower() or "auto"
        if wanted == "auto":
            target = context_device(context)
        else:
            available = get_available_devices()
            kind, index = split_device(wanted)
            # ``cuda:N`` past the last card would pass the kind check and then
            # fail inside torch with a driver message; name the cards instead.
            out_of_range = (
                kind == "cuda" and index is not None and index >= cuda_device_count()
            )
            if (wanted not in available and kind not in available) or out_of_range:
                raise ValueError(
                    f"ToDevice: this machine has no {wanted!r} device; available: "
                    f"{', '.join(available)}. Pick one of those, or 'auto' for the run's device."
                )
            target = wanted
        return {"tensor": tensor.to(target)}
