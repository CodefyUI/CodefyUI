from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


class ArgminNode(BaseNode):
    NODE_NAME = "Argmin"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Index of the smallest value along a dimension"
    DETAILS = (
        "Wraps `torch.argmin(tensor, dim, keepdim)`. The output is an int64 tensor of "
        "positions along `dim`; when the smallest value occurs more than once, the "
        "first position is returned. The dim is removed from the shape, or kept with "
        "length 1 when keepdim is on. Not differentiable. Min gives the values too."
    )
    KEYWORDS = ("torch.argmin", "argmin", "index of min", "最小值索引")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor."),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="int64 argmin indices; the reduced dim is removed (length 1 with keepdim)."),
        ]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(
                name="dim",
                param_type=ParamType.INT,
                default=-1,
                description=(
                    "Dimension to take the argmin over (-1 = last). For the predicted "
                    "class of logits use Argmax: Argmin picks the lowest score."
                ),
            ),
            ParamDefinition(
                name="keepdim",
                param_type=ParamType.BOOL,
                default=False,
                description="Keep the reduced dimension with length 1.",
            ),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        tensor = inputs["tensor"]
        if not torch.is_tensor(tensor):
            tensor = torch.as_tensor(tensor)
        from ...core.param_values import bool_param, int_param

        dim = int_param(params, "dim", node="Argmin", default=-1)
        keepdim = bool_param(params, "keepdim", node="Argmin", default=False)

        output = torch.argmin(tensor, dim=dim, keepdim=keepdim)
        return {"tensor": output}
