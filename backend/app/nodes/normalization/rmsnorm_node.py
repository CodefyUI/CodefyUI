from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ...core.stateful_module import StatefulModuleMixin


class RMSNormNode(StatefulModuleMixin, BaseNode):
    NODE_NAME = "RMSNorm"
    CATEGORY = "Normalization"
    DESCRIPTION = "Scales each sample by its root mean square"
    DETAILS = (
        "Backed by nn.RMSNorm (an equivalent module on a torch without it): "
        "$y = \\frac{x}{\\sqrt{\\mathrm{mean}(x^2) + \\epsilon}} \\gamma$ over the "
        "trailing normalized_shape dims. Unlike LayerNorm it neither subtracts "
        "the mean nor adds a bias; LLaMA-style transformers use it. "
        "normalized_shape is comma-separated integers such as 512 or 64,32. "
        "eps defaults to 1e-6 here; the layer editor's RMSNorm has no eps "
        "field and uses nn.RMSNorm's default, the machine epsilon of float32 "
        "(about 1.2e-7). Importing this node into the editor keeps its eps."
    )
    KEYWORDS: tuple[str, ...] = (
        "nn.RMSNorm", "rms_norm", "F.rms_norm", "root mean square norm",
        "RMS normalization", "LLaMA norm", "均方根正規化",
    )

    structural_params = ("normalized_shape", "eps")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Normalized output tensor"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(
                name="normalized_shape",
                param_type=ParamType.STRING,
                default="512",
                description="Shape to normalize over as comma-separated ints (e.g. '512' or '64,32')",
            ),
            ParamDefinition(name="eps", param_type=ParamType.FLOAT, default=1e-6, min_value=0.0, description="Epsilon for numerical stability"),
        ]

    @staticmethod
    def _parse_shape(raw: Any) -> list[int]:
        from ...core.param_values import parse_int_sequence

        shape = parse_int_sequence(raw, name="normalized_shape", node="RMSNorm")
        if not shape or any(d <= 0 for d in shape):
            raise ValueError(
                "RMSNorm: normalized_shape must be positive whole numbers "
                f"separated by commas (e.g. 512 or 64,32), got {raw!r}."
            )
        return list(shape)

    def build_module(self, params: dict[str, Any]) -> Any:
        from ...core.param_values import float_param
        from ..utility.sequential_modules import make_rms_norm

        return make_rms_norm(
            self._parse_shape(params.get("normalized_shape", "512")),
            eps=float_param(params, "eps", node="RMSNorm", default=1e-6, min_value=0.0),
        )

    def execute(self, inputs: dict[str, Any], params: dict[str, Any], *, context: Any = None) -> dict[str, Any]:
        import torch

        tensor = inputs["tensor"]
        shape = self._parse_shape(params.get("normalized_shape", "512"))
        if isinstance(tensor, torch.Tensor) and list(tensor.shape[-len(shape):]) != shape:
            raise ValueError(
                f"RMSNorm: normalized_shape {shape} must match the input's last "
                f"{len(shape)} dimension(s), got input shape {tuple(tensor.shape)}."
            )
        norm = self.get_or_build_module(context, params)
        return {"tensor": norm(self.match_input_dtype(tensor, norm))}
