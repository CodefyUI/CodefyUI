from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


class LogSoftmaxNode(BaseNode):
    NODE_NAME = "LogSoftmax"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Log of the softmax probabilities over a dimension, computed stably"
    DETAILS = (
        "Wraps `torch.nn.functional.log_softmax`: $x_i - \\log \\sum_j e^{x_j}$, with the "
        "maximum subtracted first so large scores do not overflow. More accurate than "
        "Log after Softmax, and the input NLLLoss expects. The output has the input's shape; "
        "integer input is promoted to float32."
    )
    KEYWORDS = ("torch.log_softmax", "F.log_softmax", "nn.LogSoftmax", "log_softmax", "logsoftmax",
                "log probabilities", "對數Softmax")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor (logits)"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Log-probabilities"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="dim", param_type=ParamType.INT, default=-1, description="Dimension along which to apply log-softmax"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch.nn.functional as F

        from ...core.param_values import int_param
        from ._binary import as_tensor
        from ._reduce import check_dims, to_float

        tensor = to_float(as_tensor(inputs["tensor"], name="tensor", node="LogSoftmax"))
        dim = int_param(params, "dim", node="LogSoftmax", default=-1)
        check_dims(tensor, (dim,), node="LogSoftmax")
        return {"tensor": F.log_softmax(tensor, dim=dim)}
