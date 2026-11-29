from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


class OneHotNode(BaseNode):
    NODE_NAME = "OneHot"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Turn class indices into one-hot vectors"
    DETAILS = (
        "Wraps `torch.nn.functional.one_hot(index, num_classes)`, then converts to "
        "float32 so the result can go into a loss or a matmul. Shape rule: a new "
        "last dim of size `num_classes` is added, so (B,) gives (B, num_classes). "
        "`num_classes=-1` uses the largest index + 1. The input must hold integers "
        "in 0..num_classes-1."
    )
    KEYWORDS: tuple[str, ...] = ("F.one_hot", "one_hot", "one-hot", "onehot", "torch.nn.functional.one_hot", "獨熱編碼", "一位有效編碼")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Integer class indices")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="One-hot float tensor")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="num_classes", param_type=ParamType.INT, default=10, description="Number of classes (-1: largest index + 1)"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch
        import torch.nn.functional as F

        from ...core.param_values import int_param
        from ._shape_args import check_new_size, index_tensor

        index = index_tensor({"tensor": inputs["tensor"]}, {}, node="OneHot", port="tensor")
        n = int_param(params, "num_classes", node="OneHot", default=10, min_value=-1)
        if n == 0:
            raise ValueError("OneHot: num_classes must be at least 1, or -1 to infer it.")
        if index.numel():
            lo, hi = int(index.min()), int(index.max())
            if lo < 0 or (n != -1 and hi >= n):
                raise ValueError(
                    f"OneHot: indices must be in 0..{n - 1 if n != -1 else 'max'}; got min {lo}, "
                    f"max {hi}. Raise num_classes or check the labels."
                )
        elif n == -1:
            raise ValueError("OneHot: num_classes=-1 cannot be inferred from an empty tensor; set it.")
        classes = n if n != -1 else int(index.max()) + 1
        # F.one_hot builds an int64 tensor before the float32 copy.
        check_new_size(index.numel() * classes, 8 + 4, node="OneHot",
                       what=f"{index.numel():,} indices x {classes:,} classes")
        return {"tensor": F.one_hot(index, n).to(torch.float32)}
