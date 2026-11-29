from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import common_dtype, require_float


class PairedCosineSimilarityNode(BaseNode):
    NODE_NAME = "PairedCosineSimilarity"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Cosine similarity of matching vectors in two tensors"
    DETAILS = (
        "Wraps `torch.nn.functional.cosine_similarity`: compares a[i] with "
        "b[i] along `dim`, $\\frac{a \\cdot b}{\\max(\\|a\\|, \\epsilon) "
        "\\max(\\|b\\|, \\epsilon)}$, and removes that dimension; the other "
        "dimensions broadcast and `dim` counts in the broadcast shape. float16 "
        "and bfloat16 input is computed in float32 and cast back. For every "
        "query against every key (retrieval, top-k) use the LLM "
        "CosineSimilarity node instead."
    )
    KEYWORDS: tuple[str, ...] = (
        "F.cosine_similarity", "torch.nn.functional.cosine_similarity", "nn.CosineSimilarity",
        "cosine similarity", "cosine", "cos sim", "similarity", "餘弦相似度",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="tensor_a", data_type=DataType.TENSOR, description="First tensor of vectors"),
            PortDefinition(name="tensor_b", data_type=DataType.TENSOR, description="Second tensor, broadcastable to the first"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Similarities in [-1, 1], dim removed")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="dim", param_type=ParamType.INT, default=-1, description="Dimension holding each vector"),
            ParamDefinition(name="eps", param_type=ParamType.FLOAT, default=1e-8, min_value=0.0,
                            description="Lower bound on each vector's norm, above 0, so a zero vector gives 0 instead of NaN"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch
        import torch.nn.functional as F

        from ...core.param_values import float_param, int_param

        node = "PairedCosineSimilarity"
        a = require_float(inputs["tensor_a"], node=node, port="tensor_a")
        b = require_float(inputs["tensor_b"], node=node, port="tensor_b")
        dim = int_param(params, "dim", node=node, default=-1)
        eps = float_param(params, "eps", node=node, default=1e-8, min_value=0.0)
        if not eps > 0:
            raise ValueError(f"{node}: eps must be above 0 (a zero vector would give NaN), got {eps}.")
        a, b = common_dtype(a, b, node=node, real_only=True)
        # torch counts dim in the broadcast shape, so check it against that rank.
        rank = max(a.dim(), b.dim())
        if rank == 0 or not -rank <= dim < rank:
            raise ValueError(
                f"{node}: dim {dim} is out of range for tensor_a {tuple(a.shape)} and tensor_b {tuple(b.shape)}.")
        low = a.dtype in (torch.float16, torch.bfloat16)
        try:
            if low:
                return {"tensor": F.cosine_similarity(a.float(), b.float(), dim=dim, eps=eps).to(a.dtype)}
            return {"tensor": F.cosine_similarity(a, b, dim=dim, eps=eps)}
        except RuntimeError as exc:
            raise ValueError(
                f"{node}: tensor_a {tuple(a.shape)} and tensor_b {tuple(b.shape)} do not broadcast "
                f"(the vectors along dim {dim} must have the same length).") from exc
