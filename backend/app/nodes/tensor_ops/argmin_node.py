from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


class ArgminNode(BaseNode):
    NODE_NAME = "Argmin"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Index of the smallest value along a dimension"
    KEYWORDS = ("torch.argmin", "argmin", "index of min", "最小值索引")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor."),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Tensor of argmin indices, without the reduced dimension."),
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
        dim = int(params.get("dim", -1))
        keepdim = bool(params.get("keepdim", False))

        output = torch.argmin(tensor, dim=dim, keepdim=keepdim)
        return {"tensor": output}
