import re
from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import require_tensor

_PORTS = ("tensor_a", "tensor_b", "tensor_c", "tensor_d")
_EQUATION = re.compile(r"^[A-Za-z.]*(,[A-Za-z.]*)*(->[A-Za-z.]*)?$")


class EinsumNode(BaseNode):
    NODE_NAME = "Einsum"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Einstein summation over one to four tensors"
    DETAILS = (
        "Wraps `torch.einsum`. The equation names each input's dimensions with "
        "letters, one comma-separated group per connected input in port order "
        "(tensor_a, then tensor_b, ...), and the letters after `->` are the "
        "output's dimensions; letters that do not appear there are summed. "
        "`ij,jk->ik` is a matrix product, `bij->bji` a transpose, `ii->` a "
        "trace, `i,j->ij` an outer product, `...ij,...jk->...ik` a batched product."
    )
    KEYWORDS: tuple[str, ...] = (
        "torch.einsum", "einsum", "einstein summation", "tensor contraction", "tensordot", "trace",
        "愛因斯坦求和", "張量縮併",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor_a", data_type=DataType.TENSOR, description="First operand"),
            PortDefinition(name="tensor_b", data_type=DataType.TENSOR, description="Second operand", optional=True),
            PortDefinition(name="tensor_c", data_type=DataType.TENSOR, description="Third operand", optional=True),
            PortDefinition(name="tensor_d", data_type=DataType.TENSOR, description="Fourth operand", optional=True),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Result of the summation")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="equation", param_type=ParamType.STRING, default="ij,jk->ik",
                            description="Subscripts, e.g. ij,jk->ik (one group per connected input)"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        raw = params.get("equation")
        # An empty equation is valid torch: "" sums nothing and returns a scalar
        # operand unchanged. Only a missing parameter is an error.
        equation = re.sub(r"\s+", "", "" if raw is None else str(raw))
        if raw is None or not _EQUATION.match(equation):
            raise ValueError(
                f"Einsum: equation {params.get('equation')!r} is not valid; use letters, "
                "one comma-separated group per input and an optional '->' output, e.g. ij,jk->ik.")
        operands = [require_tensor(inputs[p], node="Einsum", port=p) for p in _PORTS if inputs.get(p) is not None]
        groups = equation.split("->")[0].split(",")
        if len(groups) != len(operands):
            raise ValueError(
                f"Einsum: equation {equation!r} names {len(groups)} input(s) but "
                f"{len(operands)} tensor(s) are connected.")
        shapes = ", ".join(f"{g or 'scalar'} -> {tuple(t.shape)}" for g, t in zip(groups, operands))
        for group, t in zip(groups, operands):
            if "..." not in group and len(group) != t.dim():
                raise ValueError(
                    f"Einsum: subscripts {group!r} name {len(group)} dimension(s) but the "
                    f"tensor has {t.dim()} (operands: {shapes}).")
        try:
            return {"tensor": torch.einsum(equation, *operands)}
        except RuntimeError as exc:
            raise ValueError(f"Einsum: torch refused {equation!r} for operands {shapes}: {exc}") from exc
