from typing import Any

from ...core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition
from ._linalg_common import require_float, require_matrix, run_linalg


class SolveNode(BaseNode):
    NODE_NAME = "Solve"
    CATEGORY = "Tensor Operations"
    DESCRIPTION = "Solve the linear system A x = B for x"
    DETAILS = (
        "mode = exact wraps `torch.linalg.solve`: A is (..., n, n) and "
        "invertible, B is (..., n, k) or (n,); x is (..., n, k), or (..., n) "
        "for a vector B, where ... is the broadcast of the batch dimensions of "
        "A and B. A singular A stops the run with a message. "
        "mode = least_squares wraps `torch.linalg.lstsq`: A is (..., m, n), B "
        "is (..., m, k) or (m,), and x (..., n, k) or (..., n) minimises $\\|Ax - B\\|$, which also "
        "covers over- and under-determined systems."
    )
    KEYWORDS: tuple[str, ...] = (
        "torch.linalg.solve", "torch.linalg.lstsq", "torch.solve", "solve", "linear system", "lstsq",
        "least squares", "leastsquares", "linear equations", "解線性方程組", "最小平方法",
    )

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return [
            PortDefinition(name="a", data_type=DataType.TENSOR, description="Coefficient matrix A (..., n, n); (..., m, n) for least squares"),
            PortDefinition(name="b", data_type=DataType.TENSOR, description="Right-hand side B (..., n, k) or (..., n)"),
        ]

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="tensor", data_type=DataType.TENSOR, description="Solution x")]

    @classmethod
    def define_params(cls) -> list[ParamDefinition]:
        return [
            ParamDefinition(name="mode", param_type=ParamType.SELECT, default="exact", options=["exact", "least_squares"],
                            description="exact: square invertible A; least_squares: any A, minimises the residual"),
        ]

    def execute(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import torch

        mode = str(params.get("mode") or "exact")
        if mode not in ("exact", "least_squares"):
            raise ValueError(f"Solve: mode must be 'exact' or 'least_squares', got {mode!r}.")
        a = require_matrix(inputs["a"], node="Solve", port="a", square=(mode == "exact"))
        b = require_float(inputs["b"], node="Solve", port="b")
        if b.dtype != a.dtype:
            b = b.to(a.dtype)
        rows = a.shape[-2]
        b_rows = b.shape[-1] if b.dim() == 1 else b.shape[-2]
        if b.dim() == 0 or b_rows != rows:
            raise ValueError(
                f"Solve: a {tuple(a.shape)} has {rows} rows but b {tuple(b.shape)} has "
                f"{b_rows if b.dim() else 'no'} -- b must be (..., {rows}, k) or ({rows},).")
        if mode == "exact":
            try:
                return {"tensor": run_linalg(
                    torch.linalg.solve, a, b, node="Solve",
                    what="a is singular, so A x = B has no unique solution; "
                         "use mode = least_squares")}
            except RuntimeError as exc:
                raise ValueError(
                    f"Solve: a {tuple(a.shape)} and b {tuple(b.shape)} do not fit: {exc}") from exc
        vector = b.dim() == 1
        rhs = b.unsqueeze(-1) if vector else b
        try:
            batch = torch.broadcast_shapes(a.shape[:-2], rhs.shape[:-2])
        except RuntimeError as exc:
            raise ValueError(
                f"Solve: the batch dimensions of a {tuple(a.shape)} and b {tuple(b.shape)} "
                "do not broadcast.") from exc
        a = a.expand(*batch, *a.shape[-2:])
        rhs = rhs.expand(*batch, *rhs.shape[-2:])
        # lstsq's default CPU driver (gelsy) has no backward; gelsd does.
        driver = "gelsd" if a.device.type == "cpu" or a.device.type == "mps" else None

        def _lstsq(aa: Any, bb: Any) -> Any:
            return torch.linalg.lstsq(aa, bb, driver=driver).solution

        x = run_linalg(_lstsq, a, rhs, node="Solve", what="least squares did not converge")
        return {"tensor": x.squeeze(-1) if vector else x}
