from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._binary import as_tensor
from ._reduce import all_dims, check_dims, dim_params, read_dims, reduce_inputs, to_float


class VarNode(BaseNode):
    NODE_NAME = "Var"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Variance over one or more dimensions"
    DETAILS = (
        "Wraps `torch.var(tensor, dim, correction, keepdim)`. The sum of squared deviations "
        "is divided by N - correction: correction 1 (the default) is the unbiased sample "
        "variance, 0 the population one (as TensorStats reports). The named dims are "
        "removed (kept as length 1 with keepdim); blank dim reduces every element. Integer "
        "and bool input is promoted to float32. Fewer than correction + 1 elements per slice "
        "is refused rather than returned as NaN."
    )
    KEYWORDS = ("torch.var", "var", "variance", "變異數", "unbiased", "correction")

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return reduce_inputs()

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Variance")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return dim_params("reduces") + [
            ParamDefinition(name="correction", param_type=ParamType.INT, default=1, min_value=0,
                            description="Divide by N - correction: 1 is unbiased (sample), 0 is population"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import math

        import torch

        from ...core.param_values import bool_param, int_param

        tensor = as_tensor(inputs["tensor"], name="tensor", node="Var")
        dims, keepdim = read_dims(params, node="Var")
        check_dims(tensor, dims, node="Var")
        if "correction" not in params and "unbiased" in params:
            # torch's older spelling: unbiased=True is correction 1.
            correction = 1 if bool_param(params, "unbiased", node="Var", default=True) else 0
        else:
            correction = int_param(params, "correction", node="Var", default=1, min_value=0)
        tensor = to_float(tensor)
        d = all_dims(tensor, dims)
        n = math.prod(tensor.shape[x] for x in d) if tensor.dim() else 1
        if n <= correction:
            raise ValueError(
                f"Var: {n} element(s) per slice with correction={correction}; "
                f"need at least {correction + 1} (set correction to 0 for the population variance).")
        if tensor.dim() == 0:
            return {"tensor": torch.var(tensor, correction=correction)}
        return {"tensor": torch.var(tensor, dim=d, correction=correction, keepdim=keepdim)}
