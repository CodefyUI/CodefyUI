from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, PortDefinition
from ._binary import as_tensor
from ._reduce import all_dims, check_dims, dim_params, read_dims, reduce_inputs, to_float


class LogSumExpNode(BaseNode):
    NODE_NAME = "LogSumExp"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "log(sum(exp(x))) over the dims, without overflow"
    DETAILS = "Wraps `torch.logsumexp(tensor, dim, keepdim)`, which subtracts the maximum first so large inputs do not overflow. Integer and bool input is promoted to float32. A blank dim reduces every element."
    KEYWORDS = ("torch.logsumexp", "logsumexp", "log sum exp", "softmax denominator", "對數和指數")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return reduce_inputs()

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Reduced tensor")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return dim_params("reduces")

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        tensor = as_tensor(inputs["tensor"], name="tensor", node="LogSumExp")
        dims, keepdim = read_dims(params, node="LogSumExp")
        check_dims(tensor, dims, node="LogSumExp")
        tensor = to_float(tensor)
        d = all_dims(tensor, dims)
        if not d:
            # A 0-d tensor: nothing to reduce over.
            return {"tensor": torch.logsumexp(tensor, dim=(), keepdim=keepdim)}
        return {"tensor": torch.logsumexp(tensor, dim=d, keepdim=keepdim)}
