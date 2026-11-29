from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


class PowerNode(BaseNode):
    NODE_NAME = "Power"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Raise every element to a power"
    DETAILS = (
        "Wraps `torch.pow(tensor, exponent)`. When the `exponent` input is connected it "
        "is used (a tensor that broadcasts with the base, element by element); otherwise "
        "the `exponent` param is used as one number for every element. The output has "
        "the broadcast shape. An integer base with a fractional or negative exponent is "
        "computed in float32, since torch refuses a negative integer power of an integer."
    )
    KEYWORDS = ("torch.pow", "torch.float_power", "pow", "power", "exponent", "**", "square", "次方", "冪")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Base tensor"),
            PortDefinition(name="exponent", data_type=DataType.TENSOR, optional=True,
                           description="Exponent tensor (optional; overrides the exponent param)"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="tensor ** exponent")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="exponent", param_type=ParamType.FLOAT, default=2.0,
                            description="Exponent used when the exponent input is not connected"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ...core.param_values import float_param
        from ._binary import as_tensor, broadcast_call

        base = as_tensor(inputs["tensor"], name="tensor", node="Power")
        exp_in = inputs.get("exponent")
        integral = not (base.is_floating_point() or base.is_complex())
        if exp_in is not None:
            exp_t = as_tensor(exp_in, name="exponent", node="Power")
            if integral and not (exp_t.is_floating_point() or exp_t.is_complex()) and bool((exp_t < 0).any()):
                base = base.float()
            return {"tensor": broadcast_call(torch.pow, base, exp_t, node="Power")}
        exponent = float_param(params, "exponent", node="Power", default=2.0)
        if integral:
            if exponent.is_integer() and exponent >= 0:
                return {"tensor": torch.pow(base, int(exponent))}
            base = base.float()
        elif exponent.is_integer():
            return {"tensor": torch.pow(base, int(exponent))}
        return {"tensor": torch.pow(base, exponent)}
