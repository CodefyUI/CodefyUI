from typing import Any

from ...core.node_base import BaseNode, DataType, PortDefinition


class IdentityNode(BaseNode):
    NODE_NAME = "Identity"
    CATEGORY = "Utility"
    DESCRIPTION = "Passes its input through unchanged"
    DETAILS = (
        "Backed by nn.Identity: the output is the input, same shape and values. "
        "Use it as a placeholder layer, for example to switch a block off in a "
        "SequentialModel without rewiring it."
    )
    KEYWORDS: tuple[str, ...] = (
        "nn.Identity", "identity", "no-op", "passthrough", "placeholder", "恆等", "恆等映射",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Input tensor"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor", data_type=DataType.TENSOR, description="The same tensor"),
        ]

    @classmethod
    def define_params(cls) -> list:
        return []

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch.nn as nn

        return {"tensor": nn.Identity()(inputs["tensor"])}
