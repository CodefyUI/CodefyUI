from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


class BincountNode(BaseNode):
    NODE_NAME = "Bincount"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Count how often each integer 0, 1, 2, ... occurs"
    DETAILS = (
        "Wraps `torch.bincount(tensor, minlength=minlength)`. The input is a 1-D "
        "tensor of non-negative integers; the output is 1-D with "
        "`max(max(input) + 1, minlength)` entries, entry i counting the value i. "
        "Set `minlength` to the number of classes so a class that never occurs "
        "still gets a 0. Typical use: class frequencies of a label tensor."
    )
    KEYWORDS: tuple[str, ...] = ("torch.bincount", "bincount", "histogram", "count", "class counts", "計數", "次數統計")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="1-D tensor of non-negative integers")]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Count per value")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [ParamDefinition(name="minlength", param_type=ParamType.INT, default=0, description="Smallest output length (e.g. the number of classes)")]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        from ...core.param_values import int_param
        from ._shape_args import check_new_size, index_tensor

        index = index_tensor({"tensor": inputs["tensor"]}, {}, node="Bincount", port="tensor")
        if index.dim() != 1:
            raise ValueError(f"Bincount: the input must be 1-D, got shape {tuple(index.shape)}; flatten it first.")
        if index.numel() and int(index.min()) < 0:
            raise ValueError(f"Bincount: values must be 0 or more, got min {int(index.min())}.")
        minlength = int_param(params, "minlength", node="Bincount", default=0, min_value=0)
        length = max(int(index.max()) + 1 if index.numel() else 0, minlength)
        check_new_size(length, 8, node="Bincount", what=f"an output of length {length:,} (largest value + 1, or minlength)")
        return {"tensor": index.bincount(minlength=minlength)}
