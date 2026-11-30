from typing import Any

from ...core.node_base import BaseNode, ParamDefinition, ParamType, PortDefinition
from ._binary import as_tensor, binary_inputs, binary_output, broadcast_call

_ROUNDING = ["none", "floor", "trunc"]


class DivideNode(BaseNode):
    NODE_NAME = "Divide"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Element-wise quotient a / b, with broadcasting"
    DETAILS = (
        "Wraps `torch.div(a, b, rounding_mode=...)`. With rounding_mode `none` the "
        "result is true division and always floating point, even for two integer "
        "tensors (7 / 2 = 3.5). `floor` rounds down like Python's `//`; `trunc` rounds "
        "toward zero; both keep an integer dtype for integer inputs. The two shapes "
        "broadcast as in torch. An integer tensor divided by zero with floor or trunc raises, "
        "and so does the smallest integer of the dtype divided by -1 (the quotient overflows)."
    )
    KEYWORDS = ("torch.div", "torch.divide", "torch.true_divide", "torch.floor_divide",
                "div", "divide", "division", "quotient", "/", "//", "除法", "相除")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return binary_inputs()

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return binary_output("Result of a / b")

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(
                name="rounding_mode", param_type=ParamType.SELECT, default="none", options=_ROUNDING,
                description="none: true division; floor: round down (//); trunc: round toward zero",
            ),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        a = as_tensor(inputs["tensor_a"], name="tensor_a", node="Divide")
        b = as_tensor(inputs["tensor_b"], name="tensor_b", node="Divide")
        mode = str(params.get("rounding_mode", "none") or "none").strip().lower()
        if mode not in _ROUNDING:
            raise ValueError(f"Divide: rounding_mode must be one of {', '.join(_ROUNDING)}, got {mode!r}.")
        if mode == "none":
            return {"tensor": broadcast_call(torch.div, a, b, node="Divide")}
        if not (a.is_floating_point() or b.is_floating_point()) and bool((b == 0).any()):
            raise ValueError("Divide: integer tensor_b contains zero; integer division by zero is undefined.")
        result_type = torch.result_type(a, b)
        if not (result_type.is_floating_point or result_type.is_complex or result_type == torch.bool):
            # The smallest integer divided by -1 overflows: x86 traps it and
            # the process dies with SIGFPE, other CPUs return a wrong value.
            lowest = torch.iinfo(result_type).min
            overflow = broadcast_call(lambda x, y: (x == lowest) & (y == -1), a, b, node="Divide")
            if bool(overflow.any()):
                raise ValueError(
                    f"Divide: tensor_a holds {lowest}, the smallest {result_type} value, where tensor_b "
                    f"is -1; the quotient does not fit in {result_type}. Cast to a wider or float dtype first.")
        return {"tensor": broadcast_call(lambda x, y: torch.div(x, y, rounding_mode=mode), a, b, node="Divide")}
