from typing import Any

from ...core.node_base import BaseNode, DataType, PortDefinition


class DetachNode(BaseNode):
    NODE_NAME = "Detach"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Stop gradients: same values, cut off from autograd"
    DETAILS = (
        "Wraps `tensor.detach()`. The shape, dtype, device and values are unchanged "
        "and the memory is shared, but no gradient flows back through this point. "
        "Use it for targets computed from the model (a target network, a "
        "stop-gradient in a loss) or before plotting / saving a tensor."
    )
    KEYWORDS: tuple[str, ...] = ("detach", "tensor.detach", "stop gradient", "stop_gradient", "no_grad", "停止梯度", "分離")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Tensor without gradient history")]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        return {"tensor": inputs["tensor"].detach()}
