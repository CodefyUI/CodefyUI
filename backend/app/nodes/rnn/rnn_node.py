from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ...core.stateful_module import StatefulModuleMixin


class RNNNode(StatefulModuleMixin, BaseNode):
    NODE_NAME = "RNN"
    CATEGORY = "RNN"
    DESCRIPTION = "Ungated scan of a sequence: all states and the last"
    DETAILS = (
        "Backed by nn.RNN, the plain Elman layer $h_t=\\tanh(W x_t + U h_{t-1} + b)$ "
        "(or relu). The `output` port carries the last layer's hidden state at every "
        "time step (both directions side by side when bidirectional, so 2 * "
        "hidden_size wide), "
        "and `hidden` carries the final one, shaped (num_layers * directions, "
        "batch, hidden_size). With batch_first on, the input is (batch, seq_len, "
        "input_size)."
    )
    KEYWORDS: tuple[str, ...] = (
        "nn.RNN", "rnn", "Elman RNN", "vanilla RNN", "recurrent", "循環神經網路", "遞迴神經網路",
    )

    structural_params = (
        "input_size", "hidden_size", "num_layers", "nonlinearity", "batch_first", "bidirectional",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor (batch, seq_len, input_size) if batch_first=True"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="output", data_type=DataType.TENSOR, description="Output tensor containing hidden states for each time step"),
            PortDefinition(name="hidden", data_type=DataType.TENSOR, description="Final hidden state (h_n)"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="input_size", param_type=ParamType.INT, default=128, description="Number of expected features in the input"),
            ParamDefinition(name="hidden_size", param_type=ParamType.INT, default=256, description="Number of features in the hidden state"),
            ParamDefinition(name="num_layers", param_type=ParamType.INT, default=1, description="Number of recurrent layers"),
            ParamDefinition(name="nonlinearity", param_type=ParamType.SELECT, default="tanh", options=["tanh", "relu"], description="Activation applied to each new hidden state"),
            ParamDefinition(name="batch_first", param_type=ParamType.BOOL, default=True, description="If True, input/output shape is (batch, seq, feature)"),
            ParamDefinition(name="bidirectional", param_type=ParamType.BOOL, default=False, description="If True, becomes a bidirectional RNN"),
        ]

    def build_module(self, params: dict[str, Any]) -> Any:
        import torch.nn as nn

        nonlinearity = str(params.get("nonlinearity", "tanh") or "tanh")
        if nonlinearity not in ("tanh", "relu"):
            raise ValueError(
                f"RNN: nonlinearity must be 'tanh' or 'relu', got {nonlinearity!r}."
            )
        return nn.RNN(
            input_size=params.get("input_size", 128),
            hidden_size=params.get("hidden_size", 256),
            num_layers=params.get("num_layers", 1),
            nonlinearity=nonlinearity,
            batch_first=params.get("batch_first", True),
            bidirectional=params.get("bidirectional", False),
        )

    def execute(self, inputs: dict[str, Any], params: dict[str, Any], *, context: Any = None) -> dict[str, Any]:
        tensor = inputs["tensor"]
        rnn = self.get_or_build_module(context, params)
        output, h_n = rnn(self.match_input_dtype(tensor, rnn))
        return {"output": output, "hidden": h_n}
