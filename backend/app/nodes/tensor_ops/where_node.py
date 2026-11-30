from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, PortDefinition


class WhereNode(BaseNode):
    NODE_NAME = "Where"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Take a where the condition is true, b elsewhere"
    DETAILS = (
        "Wraps `torch.where(condition, a, b)`. condition, a and b broadcast together as in "
        "torch, so the output has their broadcast shape and the promoted dtype of a and b. "
        "A non-bool condition counts non-zero as true. Gradients flow to a and b."
    )
    KEYWORDS = ("torch.where", "where", "select", "if else", "ternary", "choose", "條件選擇")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="condition", data_type=DataType.TENSOR, description="Bool mask (non-zero is true)"),
            PortDefinition(name="tensor_a", data_type=DataType.TENSOR, description="Values where condition is true"),
            PortDefinition(name="tensor_b", data_type=DataType.TENSOR, description="Values where condition is false"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Selected values")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return []

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        from ._binary import as_tensor

        cond = as_tensor(inputs["condition"], name="condition", node="Where")
        a = as_tensor(inputs["tensor_a"], name="tensor_a", node="Where")
        b = as_tensor(inputs["tensor_b"], name="tensor_b", node="Where")
        if cond.dtype != torch.bool:
            cond = cond != 0
        try:
            return {"tensor": torch.where(cond, a, b)}
        except RuntimeError as exc:
            # Only a shape mismatch becomes the broadcast message; a device
            # mismatch or an allocation failure keeps torch's own words.
            if "must match the size" not in str(exc) and "broadcast" not in str(exc):
                raise
            raise ValueError(
                f"Where: condition {tuple(cond.shape)}, tensor_a {tuple(a.shape)} and tensor_b "
                f"{tuple(b.shape)} cannot be broadcast together.") from exc
