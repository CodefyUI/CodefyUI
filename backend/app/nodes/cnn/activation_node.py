from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


#: The select vocabulary; the first twelve are the pre-round-7 set, in order.
ACTIVATION_FUNCTIONS = [
    "relu", "sigmoid", "tanh", "leaky_relu", "elu", "gelu", "silu", "mish",
    "selu", "softmax", "hardswish", "prelu",
    "log_softmax", "softplus", "softsign", "hardtanh", "hardsigmoid", "relu6",
    "logsigmoid", "tanhshrink",
]


class ActivationNode(BaseNode):
    NODE_NAME = "Activation"
    CATEGORY = "CNN"
    DESCRIPTION = "Applies the selected nonlinearity; shape unchanged"
    DETAILS = (
        "Twenty functions, each the torch.nn.functional call of the same name: "
        "relu, leaky_relu, elu, gelu, silu, mish, selu, prelu, sigmoid, tanh, "
        "hardswish, softmax, log_softmax, softplus, softsign, hardtanh, "
        "hardsigmoid, relu6, logsigmoid and tanhshrink. Shape unchanged. "
        "softmax and log_softmax normalise over dim (the last dimension by "
        "default); prelu builds a fresh, untrained slope of 0.25 on every run; "
        "hardtanh clips to [-1, 1]."
    )
    KEYWORDS: tuple[str, ...] = (
        "nn.ReLU", "nn.LeakyReLU", "nn.ELU", "nn.GELU", "nn.SiLU", "Swish",
        "nn.Mish", "nn.SELU", "nn.PReLU", "nn.Sigmoid", "nn.Tanh",
        "nn.Hardswish", "nn.Softmax", "nn.LogSoftmax", "nn.Softplus",
        "nn.Softsign", "nn.Hardtanh", "nn.Hardsigmoid", "nn.ReLU6",
        "nn.LogSigmoid", "nn.Tanhshrink", "ReLU", "LeakyReLU", "GELU", "SiLU",
        "Mish", "Softmax", "LogSoftmax", "Softplus", "ReLU6", "nonlinearity",
        "激活函數", "活化函數",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Activated output tensor"),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(
                name="function",
                param_type=ParamType.SELECT,
                default="relu",
                description="Activation function to apply",
                options=list(ACTIVATION_FUNCTIONS),
            ),
            ParamDefinition(
                name="dim",
                param_type=ParamType.INT,
                default=-1,
                description="softmax / log_softmax: the dimension to normalise over (-1 = last)",
                visible_when={"function": ["log_softmax", "softmax"]},
                advanced=True,
            ),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch
        import torch.nn.functional as F

        tensor = inputs["tensor"]
        function = params.get("function", "relu")
        dim = -1
        if function in ("softmax", "log_softmax"):
            from ...core.param_values import _as_whole_number

            raw = params.get("dim", -1)
            # int() truncated 1.9 to 1 and read True as 1; a fraction is refused.
            parsed = _as_whole_number(raw)
            if parsed is None:
                raise ValueError(
                    f"Activation dim: {raw!r} is not a whole number")
            dim = parsed
            ndim = max(tensor.dim(), 1)
            if not -ndim <= dim < ndim:
                raise ValueError(
                    f"Activation dim: {dim} is out of range for a "
                    f"{tensor.dim()}-D input (use -{ndim} to {ndim - 1})")

        activations = {
            "relu": lambda x: F.relu(x),
            "sigmoid": lambda x: torch.sigmoid(x),
            "tanh": lambda x: torch.tanh(x),
            "leaky_relu": lambda x: F.leaky_relu(x, negative_slope=0.01),
            "elu": lambda x: F.elu(x),
            "gelu": lambda x: F.gelu(x),
            "silu": lambda x: F.silu(x),
            "mish": lambda x: F.mish(x),
            "selu": lambda x: F.selu(x),
            "softmax": lambda x: F.softmax(x, dim=dim),
            "log_softmax": lambda x: F.log_softmax(x, dim=dim),
            "hardswish": lambda x: F.hardswish(x),
            # The untrained PReLU slope, built on the input's own device:
            # an nn.PReLU() here held a CPU weight that MPS refused.
            "prelu": lambda x: F.prelu(x, x.new_full((1,), 0.25)),
            "softplus": lambda x: F.softplus(x),
            "softsign": lambda x: F.softsign(x),
            "hardtanh": lambda x: F.hardtanh(x),
            "hardsigmoid": lambda x: F.hardsigmoid(x),
            "relu6": lambda x: F.relu6(x),
            "logsigmoid": lambda x: F.logsigmoid(x),
            "tanhshrink": lambda x: F.tanhshrink(x),
        }
        act_fn = activations.get(function)
        if act_fn is None:
            raise ValueError(f"Unsupported activation function: {function}")
        output = act_fn(tensor)

        return {"tensor": output}
