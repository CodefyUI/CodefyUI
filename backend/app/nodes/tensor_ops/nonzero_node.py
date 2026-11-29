from typing import Any

from ...core.node_base import BaseNode, DataType, PortDefinition


class NonZeroNode(BaseNode):
    NODE_NAME = "NonZero"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Positions of the nonzero (or True) entries"
    DETAILS = (
        "Wraps `torch.nonzero(tensor)`. Shape rule: an int64 tensor of shape "
        "(count, ndim), one row of coordinates per nonzero entry, in row-major "
        "order; (0, ndim) when there are none. Feed a Compare result in to find "
        "where a condition holds. Not differentiable."
    )
    KEYWORDS: tuple[str, ...] = ("torch.nonzero", "nonzero", "argwhere", "torch.argwhere", "np.where", "find", "非零", "位置")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor or mask")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="(count, ndim) coordinates")]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        tensor = inputs["tensor"]
        if tensor.dim() == 0:
            raise ValueError("NonZero: the tensor is a scalar (0 dims); give it at least one dim.")
        return {"tensor": tensor.detach().nonzero()}
