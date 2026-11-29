from typing import Any

from ...core.node_base import BaseNode, ParamDefinition, PortDefinition
from ._binary import as_tensor, binary_inputs, binary_output, broadcast_call


class RemainderNode(BaseNode):
    NODE_NAME = "Remainder"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Element-wise remainder of a divided by b (Python's %)"
    DETAILS = "Wraps `torch.remainder(a, b)`: the result has the sign of b, like Python's `%` (use `torch.fmod` in a PythonScript node for C-style sign). The two shapes broadcast as in torch. Integer inputs give an integer result; an integer divided by zero raises."
    KEYWORDS = ("torch.remainder", "remainder", "mod", "modulo", "%", "torch.fmod", "餘數", "取餘")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return binary_inputs()

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return binary_output("a mod b")

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return []

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        a = as_tensor(inputs["tensor_a"], name="tensor_a", node="Remainder")
        b = as_tensor(inputs["tensor_b"], name="tensor_b", node="Remainder")
        if not (a.is_floating_point() or b.is_floating_point()) and bool((b == 0).any()):
            raise ValueError("Remainder: integer tensor_b contains zero; the remainder is undefined.")
        result_type = torch.result_type(a, b)
        if not (result_type.is_floating_point or result_type.is_complex or result_type == torch.bool):
            # x % -1 is 0 for every integer, but computing it for the dtype's
            # smallest value is the overflowing division that x86 traps with
            # SIGFPE. x % 1 is also 0 and cannot overflow.
            b = torch.where(b == -1, torch.ones_like(b), b)
        return {"tensor": broadcast_call(torch.remainder, a, b, node="Remainder")}
