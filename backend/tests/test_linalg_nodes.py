"""Tests for the linear-algebra, distance and normalisation tensor nodes."""

from __future__ import annotations

import pytest
import torch

from app.nodes.tensor_ops.cdist_node import CdistNode
from app.nodes.tensor_ops.cholesky_node import CholeskyNode
from app.nodes.tensor_ops.cross_node import CrossNode
from app.nodes.tensor_ops.determinant_node import DeterminantNode
from app.nodes.tensor_ops.dot_node import DotNode
from app.nodes.tensor_ops.eigh_node import EighNode
from app.nodes.tensor_ops.inverse_node import InverseNode
from app.nodes.tensor_ops.kron_node import KronNode
from app.nodes.tensor_ops.lp_normalize_node import LpNormalizeNode
from app.nodes.tensor_ops.norm_node import NormNode
from app.nodes.tensor_ops.outer_node import OuterNode
from app.nodes.tensor_ops.qr_node import QRNode
from app.nodes.tensor_ops.solve_node import SolveNode
from app.nodes.tensor_ops.svd_node import SVDNode

ALL = [CdistNode, CholeskyNode, CrossNode, DeterminantNode, DotNode, EighNode, InverseNode,
       KronNode, LpNormalizeNode, NormNode, OuterNode, QRNode, SolveNode, SVDNode]


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _spd(*batch: int, n: int = 4) -> torch.Tensor:
    m = torch.randn(*batch, n, n, dtype=torch.float64)
    return m @ m.transpose(-1, -2) + n * torch.eye(n, dtype=torch.float64)


@pytest.mark.parametrize("cls", ALL)
def test_metadata(cls):
    assert cls.CATEGORY == "Tensor Operations"
    assert cls.DESCRIPTION and cls.DETAILS
    assert "torch." in cls.DETAILS
    assert cls.KEYWORDS and all(isinstance(k, str) for k in cls.KEYWORDS)


# ---- products ---------------------------------------------------------------

@pytest.mark.parametrize("n", [3, 17])
def test_dot_matches_torch(n):
    a, b = torch.randn(n, requires_grad=True), torch.randn(n)
    out = DotNode().execute({"tensor_a": a, "tensor_b": b}, {})["tensor"]
    assert torch.allclose(out, torch.dot(a, b))
    out.backward()
    assert torch.allclose(a.grad, b)


def test_dot_rejects_matrix():
    with pytest.raises(ValueError, match=r"Dot: tensor_a \(2, 3\).*1-D"):
        DotNode().execute({"tensor_a": torch.ones(2, 3), "tensor_b": torch.ones(3)}, {})


@pytest.mark.parametrize("shapes", [(3, 4), (1, 7)])
def test_outer_matches_torch(shapes):
    a = torch.randn(shapes[0], requires_grad=True)
    b = torch.randn(shapes[1])
    out = OuterNode().execute({"tensor_a": a, "tensor_b": b}, {})["tensor"]
    assert torch.allclose(out, torch.outer(a, b))
    out.sum().backward()
    assert a.grad is not None


def test_outer_rejects_2d():
    with pytest.raises(ValueError, match="Outer: .*1-D"):
        OuterNode().execute({"tensor_a": torch.ones(2, 2), "tensor_b": torch.ones(2)}, {})


@pytest.mark.parametrize("shape,dim", [((3,), -1), ((5, 3), 1), ((3, 6), 0)])
def test_cross_matches_torch(shape, dim):
    a = torch.randn(*shape, requires_grad=True)
    b = torch.randn(*shape)
    out = CrossNode().execute({"tensor_a": a, "tensor_b": b}, {"dim": dim})["tensor"]
    assert torch.allclose(out, torch.linalg.cross(a, b, dim=dim))
    out.sum().backward()
    assert a.grad is not None


def test_cross_needs_size_three():
    with pytest.raises(ValueError, match="Cross: tensor_a has shape \\(4,\\); dim=-1 must name a dimension of size 3"):
        CrossNode().execute({"tensor_a": torch.ones(4), "tensor_b": torch.ones(4)}, {"dim": -1})


@pytest.mark.parametrize("sa,sb", [((2, 3), (4, 5)), ((3,), (2, 2))])
def test_kron_matches_torch(sa, sb):
    a = torch.randn(*sa, requires_grad=True)
    b = torch.randn(*sb)
    out = KronNode().execute({"tensor_a": a, "tensor_b": b}, {})["tensor"]
    assert torch.allclose(out, torch.kron(a, b))
    out.sum().backward()
    assert a.grad is not None


def test_kron_refuses_huge_result():
    with pytest.raises(ValueError, match="Kron: .*too large"):
        KronNode().execute({"tensor_a": torch.ones(100, 100), "tensor_b": torch.ones(100, 100)}, {})


# ---- norm -------------------------------------------------------------------

@pytest.mark.parametrize("shape,ord_,dim,keepdim", [
    ((5,), "2", "", False), ((3, 4), "1", "1", True), ((2, 3, 4), "inf", "0,2", False),
    ((6,), "0", "", False),
])
def test_vector_norm_matches_torch(shape, ord_, dim, keepdim):
    x = torch.randn(*shape)
    out = NormNode().execute({"tensor": x}, {"kind": "vector", "ord": ord_, "dim": dim, "keepdim": keepdim})["tensor"]
    dims = tuple(int(d) for d in dim.split(",")) if dim else None
    assert torch.allclose(out, torch.linalg.vector_norm(x, ord=float(ord_), dim=dims, keepdim=keepdim))


def test_custom_ord():
    x = torch.randn(7)
    out = NormNode().execute({"tensor": x}, {"ord": "custom", "custom_ord": 3})["tensor"]
    assert torch.allclose(out, torch.linalg.vector_norm(x, ord=3))


@pytest.mark.parametrize("shape,ord_", [((3, 4), "fro"), ((2, 4, 4), "nuc"), ((2, 3, 5), "2"), ((4, 4), "-inf")])
def test_matrix_norm_matches_torch(shape, ord_):
    x = torch.randn(*shape, dtype=torch.float64)
    out = NormNode().execute({"tensor": x}, {"kind": "matrix", "ord": ord_})["tensor"]
    expected_ord = ord_ if ord_ in ("fro", "nuc") else float(ord_)
    assert torch.allclose(out, torch.linalg.matrix_norm(x, ord=expected_ord))


def test_norm_gradient_at_zero_is_finite():
    x = torch.zeros(4, requires_grad=True)
    NormNode().execute({"tensor": x}, {})["tensor"].backward()
    assert torch.isfinite(x.grad).all()
    y = torch.randn(4, requires_grad=True)
    NormNode().execute({"tensor": y}, {})["tensor"].backward()
    assert torch.allclose(y.grad, y.detach() / y.detach().norm())


@pytest.mark.parametrize("params,msg", [
    ({"kind": "vector", "ord": "fro"}, "ord=fro is a matrix norm"),
    ({"kind": "matrix", "ord": "0"}, "ord=0 .* vector norm"),
    ({"ord": "7"}, "ord must be one of"),
    ({"dim": "5"}, "dim 5 is out of range"),
    ({"kind": "matrix", "dim": "0"}, "exactly two dimensions"),
])
def test_norm_bad_params(params, msg):
    with pytest.raises(ValueError, match=f"Norm: .*{msg}"):
        NormNode().execute({"tensor": torch.ones(2, 3)}, params)


def test_norm_casts_integers():
    out = NormNode().execute({"tensor": torch.tensor([3, 4])}, {})["tensor"]
    assert out.item() == pytest.approx(5.0)


# ---- inverse / determinant / solve -------------------------------------------

@pytest.mark.parametrize("batch", [(), (3,), (2, 2)])
def test_inverse_matches_torch(batch):
    a = _spd(*batch).requires_grad_(True)
    out = InverseNode().execute({"tensor": a}, {})["tensor"]
    assert torch.allclose(out, torch.linalg.inv(a))
    eye = torch.eye(4, dtype=a.dtype).expand(*batch, 4, 4)
    assert torch.allclose(a @ out, eye, atol=1e-10)
    out.sum().backward()
    assert a.grad is not None


def test_inverse_float32_tolerance():
    a = _spd(n=6).float()
    out = InverseNode().execute({"tensor": a}, {})["tensor"]
    assert torch.allclose(a @ out, torch.eye(6), atol=1e-4)


def test_inverse_singular_message():
    singular = torch.tensor([[1.0, 2.0], [2.0, 4.0]])
    with pytest.raises(ValueError, match=r"Inverse: the matrix is singular .*mode = pseudo .*\(input shape \(2, 2\)\)"):
        InverseNode().execute({"tensor": singular}, {})


def test_inverse_not_square():
    with pytest.raises(ValueError, match=r"Inverse: tensor must be square .*\(2, 3\)"):
        InverseNode().execute({"tensor": torch.ones(2, 3)}, {})


@pytest.mark.parametrize("shape", [(3, 5), (2, 4, 2)])
def test_pseudo_inverse(shape):
    a = torch.randn(*shape, dtype=torch.float64)
    out = InverseNode().execute({"tensor": a}, {"mode": "pseudo"})["tensor"]
    assert torch.allclose(out, torch.linalg.pinv(a))
    assert torch.allclose(a @ out @ a, a, atol=1e-10)
    singular = torch.tensor([[1.0, 2.0], [2.0, 4.0]])
    assert torch.isfinite(InverseNode().execute({"tensor": singular}, {"mode": "pseudo"})["tensor"]).all()


@pytest.mark.parametrize("batch", [(), (5,)])
def test_determinant_and_log(batch):
    a = torch.randn(*batch, 3, 3, dtype=torch.float64, requires_grad=True)
    res = DeterminantNode().execute({"tensor": a}, {})
    assert torch.allclose(res["tensor"], torch.linalg.det(a))
    assert torch.equal(res["sign"], torch.sign(torch.linalg.det(a)).detach())
    res["tensor"].sum().backward()
    assert a.grad is not None
    log = DeterminantNode().execute({"tensor": a.detach()}, {"log": True})
    sign, logabs = torch.linalg.slogdet(a.detach())
    assert torch.allclose(log["tensor"], logabs)
    assert torch.equal(log["sign"], sign)


def test_logdet_stays_finite_where_det_underflows():
    a = torch.eye(400) * 0.1
    assert DeterminantNode().execute({"tensor": a}, {})["tensor"].item() == 0.0
    out = DeterminantNode().execute({"tensor": a}, {"log": True})
    assert out["tensor"].item() == pytest.approx(400 * torch.log(torch.tensor(0.1)).item(), rel=1e-4)


def test_determinant_needs_square():
    with pytest.raises(ValueError, match="Determinant: tensor must be square"):
        DeterminantNode().execute({"tensor": torch.ones(2, 3)}, {})


@pytest.mark.parametrize("batch,k", [((), 2), ((3,), 1), ((2,), None)])
def test_solve_matches_torch(batch, k):
    a = _spd(*batch).requires_grad_(True)
    b = torch.randn(*batch, 4, k, dtype=torch.float64) if k else torch.randn(4, dtype=torch.float64)
    x = SolveNode().execute({"a": a, "b": b}, {})["tensor"]
    assert torch.allclose(x, torch.linalg.solve(a, b))
    x.sum().backward()
    assert a.grad is not None


def test_solve_singular_message():
    singular = torch.tensor([[1.0, 2.0], [2.0, 4.0]])
    with pytest.raises(ValueError, match="Solve: a is singular.*least_squares"):
        SolveNode().execute({"a": singular, "b": torch.ones(2)}, {})


def test_solve_row_mismatch():
    with pytest.raises(ValueError, match=r"Solve: a \(3, 3\) has 3 rows but b \(4, 1\) has 4"):
        SolveNode().execute({"a": torch.eye(3), "b": torch.ones(4, 1)}, {})


@pytest.mark.parametrize("shape,k", [((6, 3), 2), ((2, 5, 2), None)])
def test_least_squares(shape, k):
    a = torch.randn(*shape, dtype=torch.float64, requires_grad=True)
    rows = shape[-2]
    batch = shape[:-2]
    b = torch.randn(*batch, rows, k, dtype=torch.float64) if k else torch.randn(rows, dtype=torch.float64)
    x = SolveNode().execute({"a": a, "b": b}, {"mode": "least_squares"})["tensor"]
    rhs = b if k else b.unsqueeze(-1).expand(*batch, rows, 1)
    expected = torch.linalg.pinv(a.detach()) @ rhs
    assert torch.allclose(x if k else x.unsqueeze(-1), expected, atol=1e-8)
    x.sum().backward()
    assert a.grad is not None


# ---- decompositions -----------------------------------------------------------

@pytest.mark.parametrize("shape", [(5, 3), (2, 3, 4)])
@pytest.mark.parametrize("full", [False, True])
def test_svd_reconstructs(shape, full):
    a = torch.randn(*shape, dtype=torch.float64, requires_grad=True)
    res = SVDNode().execute({"tensor": a}, {"full_matrices": full})
    u, s, vh = res["u"], res["s"], res["vh"]
    k = min(shape[-2:])
    assert torch.allclose(s, torch.linalg.svdvals(a))
    rec = u[..., :, :k] @ torch.diag_embed(s) @ vh[..., :k, :]
    assert torch.allclose(rec, a, atol=1e-10)
    if full:
        assert u.shape[-1] == shape[-2] and vh.shape[-1] == shape[-1]
    s.sum().backward()
    assert a.grad is not None


def test_svd_float32():
    a = torch.randn(8, 6)
    res = SVDNode().execute({"tensor": a}, {})
    assert torch.allclose(res["u"] @ torch.diag(res["s"]) @ res["vh"], a, atol=1e-5)


def test_svd_rejects_vector():
    with pytest.raises(ValueError, match="SVD: tensor must have at least 2 dimensions"):
        SVDNode().execute({"tensor": torch.ones(3)}, {})


@pytest.mark.parametrize("shape", [(5, 3), (2, 3, 4)])
@pytest.mark.parametrize("mode", ["reduced", "complete"])
def test_qr_reconstructs(shape, mode):
    a = torch.randn(*shape, dtype=torch.float64, requires_grad=True)
    res = QRNode().execute({"tensor": a}, {"mode": mode})
    q, r = res["q"], res["r"]
    assert torch.allclose(q @ r, a, atol=1e-10)
    eye = torch.eye(q.shape[-1], dtype=a.dtype)
    assert torch.allclose(q.transpose(-1, -2) @ q, eye.expand_as(q.transpose(-1, -2) @ q), atol=1e-10)
    assert torch.allclose(r, torch.triu(r))
    if mode == "reduced" or shape[-2] <= shape[-1]:
        r.sum().backward()
        assert a.grad is not None


def test_qr_bad_mode():
    with pytest.raises(ValueError, match="QR: mode must be"):
        QRNode().execute({"tensor": torch.ones(2, 2)}, {"mode": "r"})


@pytest.mark.parametrize("batch", [(), (3,)])
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky(batch, upper):
    a = _spd(*batch).requires_grad_(True)
    f = CholeskyNode().execute({"tensor": a}, {"upper": upper})["tensor"]
    assert torch.allclose(f, torch.linalg.cholesky(a, upper=upper))
    rec = f.transpose(-1, -2) @ f if upper else f @ f.transpose(-1, -2)
    assert torch.allclose(rec, a, atol=1e-10)
    f.sum().backward()
    assert a.grad is not None


def test_cholesky_not_positive_definite():
    with pytest.raises(ValueError, match="Cholesky: the matrix is not symmetric positive definite"):
        CholeskyNode().execute({"tensor": torch.tensor([[1.0, 2.0], [2.0, 1.0]])}, {})


@pytest.mark.parametrize("batch", [(), (2, 3)])
def test_eigh_reconstructs(batch):
    m = torch.randn(*batch, 4, 4, dtype=torch.float64)
    a = (m + m.transpose(-1, -2)).requires_grad_(True)
    res = EighNode().execute({"tensor": a}, {})
    w, v = res["eigenvalues"], res["eigenvectors"]
    assert torch.allclose(w, torch.linalg.eigvalsh(a))
    assert torch.all(w[..., 1:] >= w[..., :-1])
    assert torch.allclose(v @ torch.diag_embed(w) @ v.transpose(-1, -2), a, atol=1e-10)
    w.sum().backward()
    assert a.grad is not None


def test_eigh_bad_uplo():
    with pytest.raises(ValueError, match="Eigh: uplo must be"):
        EighNode().execute({"tensor": torch.eye(2)}, {"uplo": "X"})


# ---- distances and normalisation --------------------------------------------

@pytest.mark.parametrize("sa,sb,p", [((4, 3), (5, 3), 2.0), ((2, 6, 8), (2, 3, 8), 1.0), ((3, 2), (3, 2), 3.0)])
def test_cdist_matches_torch(sa, sb, p):
    a = torch.randn(*sa, requires_grad=True)
    b = torch.randn(*sb)
    out = CdistNode().execute({"tensor_a": a, "tensor_b": b}, {"p": p})["tensor"]
    assert torch.allclose(out, torch.cdist(a, b, p=p))
    out.sum().backward()
    assert a.grad is not None


def test_cdist_dimension_mismatch():
    with pytest.raises(ValueError, match=r"Cdist: tensor_a \(4, 3\) and tensor_b \(5, 2\)"):
        CdistNode().execute({"tensor_a": torch.ones(4, 3), "tensor_b": torch.ones(5, 2)}, {})


def test_cdist_negative_p():
    with pytest.raises(ValueError, match="Cdist: p"):
        CdistNode().execute({"tensor_a": torch.ones(4, 3), "tensor_b": torch.ones(5, 3)}, {"p": -1})


@pytest.mark.parametrize("shape,dim,p", [((4, 5), -1, 2.0), ((2, 3, 4), 1, 1.0)])
def test_lp_normalize_matches_torch(shape, dim, p):
    x = torch.randn(*shape, requires_grad=True)
    out = LpNormalizeNode().execute({"tensor": x}, {"dim": dim, "p": p})["tensor"]
    assert torch.allclose(out, torch.nn.functional.normalize(x, p=p, dim=dim))
    assert torch.allclose(out.norm(p=p, dim=dim), torch.ones(()))
    out.sum().backward()
    assert x.grad is not None


def test_lp_normalize_zero_vector_stays_zero():
    out = LpNormalizeNode().execute({"tensor": torch.zeros(2, 3)}, {})["tensor"]
    assert torch.equal(out, torch.zeros(2, 3))


def test_lp_normalize_bad_dim():
    with pytest.raises(ValueError, match="LpNormalize: dim 4 is out of range"):
        LpNormalizeNode().execute({"tensor": torch.ones(2, 3)}, {"dim": 4})


def _mps_only_op(*tensors):
    """Stands in for a linalg op MPS lacks: raises what MPS raises off the CPU."""
    for t in tensors:
        if t.device.type != "cpu":
            raise NotImplementedError(
                "The operator 'aten::linalg_qr.out' is not currently implemented for the MPS device.")
    a, b = tensors
    return a * 2, b + 1


def test_cpu_inputs_do_not_take_the_fallback():
    from app.nodes.tensor_ops import _linalg_common

    calls = []

    def fn(t):
        calls.append(t)
        return t * 2

    x = torch.ones(2)
    assert torch.equal(_linalg_common.on_cpu_if_mps(fn, x), x * 2)
    assert calls[0] is x  # not copied


_needs_mps = pytest.mark.skipif(
    not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()), reason="needs an MPS device")


@_needs_mps
def test_mps_input_is_computed_on_cpu_and_moved_back_with_gradients():
    from app.nodes.tensor_ops import _linalg_common

    a = torch.tensor([1.0, 2.0], device="mps", requires_grad=True)
    b = torch.tensor([3.0], device="mps", requires_grad=True)
    with pytest.raises(NotImplementedError):
        _mps_only_op(a, b)  # the stub really refuses MPS input
    out_a, out_b = _linalg_common.on_cpu_if_mps(_mps_only_op, a, b)
    assert out_a.device.type == "mps" and out_b.device.type == "mps"
    assert torch.equal(out_a.cpu(), torch.tensor([2.0, 4.0]))
    assert torch.equal(out_b.cpu(), torch.tensor([4.0]))
    (out_a.sum() + out_b.sum()).backward()
    assert torch.equal(a.grad.cpu(), torch.tensor([2.0, 2.0]))
    assert torch.equal(b.grad.cpu(), torch.tensor([1.0]))
    single = _linalg_common.on_cpu_if_mps(lambda t: _mps_only_op(t, t)[0], a)
    assert single.device.type == "mps"


@_needs_mps
def test_qr_node_on_mps_input():
    """linalg_qr is not implemented on MPS; the node still answers on MPS."""
    x = torch.randn(4, 3, dtype=torch.float32)
    out = QRNode().execute({"tensor": x.to("mps")}, {})
    assert out["q"].device.type == "mps"
    assert torch.allclose((out["q"] @ out["r"]).cpu(), x, atol=1e-5)


def test_least_squares_on_cuda_is_sent_to_cpu(monkeypatch):
    """Solve's least squares lists cuda among the devices computed on the CPU."""
    from app.nodes.tensor_ops import _linalg_common

    seen = {}
    real = _linalg_common.on_cpu_if_mps

    def spy(fn, *tensors, devices=("mps",)):
        seen["devices"] = devices
        return real(fn, *tensors, devices=devices)

    monkeypatch.setattr(_linalg_common, "on_cpu_if_mps", spy)
    a = torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    x = SolveNode().execute({"a": a, "b": torch.ones(3, 1)}, {"mode": "least_squares"})["tensor"]
    assert "cuda" in seen["devices"] and "mps" in seen["devices"]
    # rank deficient: gelsd gives the minimum-norm answer, gels would refuse
    assert torch.allclose(x, torch.tensor([[6.0 / 14.0], [0.0]]), atol=1e-6)


# ---- einsum -----------------------------------------------------------------

from app.nodes.tensor_ops.einsum_node import EinsumNode  # noqa: E402


@pytest.mark.parametrize("eq,shapes", [
    ("ij,jk->ik", [(3, 4), (4, 5)]),
    ("bij,bjk->bik", [(2, 3, 4), (2, 4, 2)]),
    ("ii->", [(4, 4)]),
    ("i,j->ij", [(3,), (2,)]),
    ("...ij,...jk->...ik", [(2, 3, 4), (4, 2)]),
    ("ij,jk,kl->il", [(2, 3), (3, 4), (4, 2)]),
    (" b i j -> b j i ", [(2, 3, 4)]),
])
def test_einsum_matches_torch(eq, shapes):
    ops = [torch.randn(*s, requires_grad=True) for s in shapes]
    inputs = dict(zip(["tensor_a", "tensor_b", "tensor_c", "tensor_d"], ops))
    out = EinsumNode().execute(inputs, {"equation": eq})["tensor"]
    assert torch.allclose(out, torch.einsum(eq.replace(" ", ""), *ops), atol=1e-6)
    out.sum().backward()
    assert ops[0].grad is not None


@pytest.mark.parametrize("eq,msg", [
    ("ij;jk", "is not valid"),
    ("ij,jk,kl->il", r"names 3 input\(s\) but 2"),
    ("ijk,jk->ik", r"'ijk' name 3 dimension\(s\) but the tensor has 2"),
    ("ij,jk->ik", r"torch refused 'ij,jk->ik' for operands ij -> \(3, 4\), jk -> \(5, 2\)"),
])
def test_einsum_errors(eq, msg):
    with pytest.raises(ValueError, match=f"Einsum: .*{msg}"):
        EinsumNode().execute({"tensor_a": torch.ones(3, 4), "tensor_b": torch.ones(5, 2)}, {"equation": eq})


def test_einsum_metadata():
    assert EinsumNode.CATEGORY == "Tensor Operations" and EinsumNode.KEYWORDS
    assert len(EinsumNode.DESCRIPTION) <= 56


# ---- trace / diagonal ---------------------------------------------------------

from app.nodes.tensor_ops.diagonal_node import DiagonalNode  # noqa: E402
from app.nodes.tensor_ops.trace_node import TraceNode  # noqa: E402


@pytest.mark.parametrize("shape", [(4, 4), (3, 5), (2, 3, 3)])
def test_trace(shape):
    x = torch.randn(*shape, requires_grad=True)
    out = TraceNode().execute({"tensor": x}, {})["tensor"]
    if x.dim() == 2:
        assert torch.allclose(out, torch.trace(x))
    else:
        assert torch.allclose(out, torch.stack([torch.trace(m) for m in x]))
    out.sum().backward()
    assert x.grad is not None


def test_trace_rejects_vector():
    with pytest.raises(ValueError, match="Trace: tensor must have at least 2 dimensions"):
        TraceNode().execute({"tensor": torch.ones(3)}, {})


@pytest.mark.parametrize("shape,offset", [((4, 4), 0), ((3, 5), 1), ((2, 4, 4), -1)])
def test_diagonal_extract(shape, offset):
    x = torch.randn(*shape, requires_grad=True)
    out = DiagonalNode().execute({"tensor": x}, {"offset": offset})["tensor"]
    assert torch.equal(out, torch.diagonal(x, offset=offset, dim1=-2, dim2=-1))
    out.sum().backward()
    assert x.grad is not None


@pytest.mark.parametrize("shape,offset", [((3,), 0), ((2, 3), 1)])
def test_diagonal_build(shape, offset):
    x = torch.randn(*shape)
    out = DiagonalNode().execute({"tensor": x}, {"mode": "build", "offset": offset})["tensor"]
    assert torch.equal(out, torch.diag_embed(x, offset=offset))
    if x.dim() == 1:
        assert torch.equal(out, torch.diag(x, offset))


def test_diagonal_extract_needs_matrix():
    with pytest.raises(ValueError, match="Diagonal: extract needs a matrix.*mode to build"):
        DiagonalNode().execute({"tensor": torch.ones(3)}, {})


# ---- interpolate --------------------------------------------------------------

import torch.nn.functional as F  # noqa: E402

from app.nodes.tensor_ops.interpolate_node import InterpolateNode  # noqa: E402


@pytest.mark.parametrize("shape,params,kwargs", [
    ((1, 2, 4, 4), {"scale_factor": 2.0, "mode": "nearest"}, {"scale_factor": 2.0, "mode": "nearest"}),
    ((2, 3, 5, 7), {"size": "8,9", "mode": "bilinear", "align_corners": True},
     {"size": (8, 9), "mode": "bilinear", "align_corners": True}),
    ((1, 1, 6, 6), {"size": "3", "mode": "area"}, {"size": 3, "mode": "area"}),
    ((1, 2, 4, 4), {"scale_factor": 1.5, "mode": "bicubic"}, {"scale_factor": 1.5, "mode": "bicubic", "align_corners": False}),
    ((2, 3, 10), {"size": "4", "mode": "linear"}, {"size": 4, "mode": "linear", "align_corners": False}),
])
def test_interpolate_matches_torch(shape, params, kwargs):
    x = torch.randn(*shape, requires_grad=True)
    out = InterpolateNode().execute({"tensor": x}, params)["tensor"]
    assert torch.allclose(out, F.interpolate(x, **kwargs))
    out.sum().backward()
    assert x.grad is not None


@pytest.mark.parametrize("shape,params,msg", [
    ((4, 4), {}, "tensor must be"),
    ((1, 1, 4, 4), {"mode": "trilinear"}, "needs a 5-D input"),
    ((1, 1, 4, 4), {"size": "2,3,4"}, "size must be 1 or 2 positive"),
    ((1, 1, 4, 4), {"scale_factor": 0}, "scale_factor must be greater than 0"),
])
def test_interpolate_errors(shape, params, msg):
    with pytest.raises(ValueError, match=f"Interpolate: .*{msg}"):
        InterpolateNode().execute({"tensor": torch.ones(*shape)}, params)


# ---- paired cosine similarity / pairwise distance -------------------------------

from app.nodes.tensor_ops.paired_cosine_similarity_node import PairedCosineSimilarityNode  # noqa: E402
from app.nodes.tensor_ops.pairwise_distance_node import PairwiseDistanceNode  # noqa: E402


@pytest.mark.parametrize("sa,sb,dim", [((4, 8), (4, 8), -1), ((2, 5, 3), (1, 5, 3), 1), ((6,), (6,), 0)])
def test_paired_cosine_matches_torch(sa, sb, dim):
    a = torch.randn(*sa, requires_grad=True)
    b = torch.randn(*sb)
    out = PairedCosineSimilarityNode().execute({"tensor_a": a, "tensor_b": b}, {"dim": dim})["tensor"]
    assert torch.allclose(out, F.cosine_similarity(a, b, dim=dim))
    out.sum().backward()
    assert a.grad is not None


def test_paired_cosine_zero_vector_is_zero():
    out = PairedCosineSimilarityNode().execute({"tensor_a": torch.zeros(2, 3), "tensor_b": torch.ones(2, 3)}, {})
    assert torch.equal(out["tensor"], torch.zeros(2))


def test_paired_cosine_mismatch():
    with pytest.raises(ValueError, match=r"PairedCosineSimilarity: tensor_a \(2, 3\) and tensor_b \(2, 4\) do not broadcast"):
        PairedCosineSimilarityNode().execute({"tensor_a": torch.ones(2, 3), "tensor_b": torch.ones(2, 4)}, {})


@pytest.mark.parametrize("sa,sb,p,keepdim", [((4, 8), (4, 8), 2.0, False), ((2, 5, 3), (5, 3), 1.0, True)])
def test_pairwise_distance_matches_torch(sa, sb, p, keepdim):
    a = torch.randn(*sa, requires_grad=True)
    b = torch.randn(*sb)
    out = PairwiseDistanceNode().execute({"tensor_a": a, "tensor_b": b}, {"p": p, "keepdim": keepdim})["tensor"]
    assert torch.allclose(out, F.pairwise_distance(a, b, p=p, keepdim=keepdim))
    out.sum().backward()
    assert a.grad is not None


def test_pairwise_distance_mismatch():
    with pytest.raises(ValueError, match="PairwiseDistance: .*same vector length"):
        PairwiseDistanceNode().execute({"tensor_a": torch.ones(2, 3), "tensor_b": torch.ones(2, 4)}, {})


# ---- matrix rank / tensordot --------------------------------------------------

from app.nodes.tensor_ops.matrix_rank_node import MatrixRankNode  # noqa: E402
from app.nodes.tensor_ops.tensordot_node import TensordotNode  # noqa: E402


@pytest.mark.parametrize("a", [
    torch.randn(5, 3), torch.randn(2, 4, 4), torch.tensor([[1.0, 2.0], [2.0, 4.0]]), torch.zeros(3, 3),
])
def test_matrix_rank_matches_torch(a):
    out = MatrixRankNode().execute({"tensor": a}, {})["tensor"]
    assert torch.equal(out, torch.linalg.matrix_rank(a))


def test_matrix_rank_tolerance_and_hermitian():
    a = torch.diag(torch.tensor([1.0, 1e-3, 0.0]))
    assert MatrixRankNode().execute({"tensor": a}, {})["tensor"].item() == 2
    assert MatrixRankNode().execute({"tensor": a}, {"atol": 1e-2})["tensor"].item() == 1
    assert MatrixRankNode().execute({"tensor": a}, {"hermitian": True})["tensor"].item() == 2
    with pytest.raises(ValueError, match="MatrixRank: hermitian needs a square matrix"):
        MatrixRankNode().execute({"tensor": torch.ones(2, 3)}, {"hermitian": True})


@pytest.mark.parametrize("sa,sb,params,dims", [
    ((3, 4), (4, 5), {}, 1),
    ((2, 3, 4), (3, 4, 5), {"dims": 2}, 2),
    ((3, 4, 5), (5, 4, 2), {"dims_a": "1,2", "dims_b": "1,0"}, ([1, 2], [1, 0])),
    ((3,), (4,), {"dims": 0}, 0),
])
def test_tensordot_matches_torch(sa, sb, params, dims):
    a = torch.randn(*sa, requires_grad=True)
    b = torch.randn(*sb)
    out = TensordotNode().execute({"tensor_a": a, "tensor_b": b}, params)["tensor"]
    assert torch.allclose(out, torch.tensordot(a, b, dims=dims), atol=1e-6)
    out.sum().backward()
    assert a.grad is not None


@pytest.mark.parametrize("params,msg", [
    ({"dims": 1}, r"dims=1 needs the last 1 dims of tensor_a \(3, 4\)"),
    ({"dims_a": "1"}, "must list the same number"),
    ({"dims_a": "1", "dims_b": "0"}, r"dim 1 of tensor_a \(3, 4\) has size 4 but dim 0"),
    ({"dims_a": "5", "dims_b": "0"}, "dims_a has 5, out of range"),
])
def test_tensordot_errors(params, msg):
    with pytest.raises(ValueError, match=f"Tensordot: .*{msg}"):
        TensordotNode().execute({"tensor_a": torch.ones(3, 4), "tensor_b": torch.ones(5, 2)}, params)


# ---- fft ---------------------------------------------------------------------

from app.nodes.tensor_ops.fft_node import FFTNode  # noqa: E402


@pytest.mark.parametrize("op", ["fft", "ifft", "rfft"])
@pytest.mark.parametrize("shape,dim,norm,n", [((16,), -1, "backward", ""), ((3, 10), 0, "ortho", "4"), ((2, 5, 8), 1, "forward", "")])
def test_fft_matches_torch(op, shape, dim, norm, n):
    x = torch.randn(*shape, requires_grad=True)
    res = FFTNode().execute({"tensor": x}, {"op": op, "dim": dim, "norm": norm, "n": n})
    ref = getattr(torch.fft, op)(x, n=int(n) if n else None, dim=dim, norm=norm)
    assert torch.allclose(res["real"], ref.real, atol=1e-5)
    assert torch.allclose(res["imag"], ref.imag, atol=1e-5)
    assert torch.allclose(res["magnitude"], ref.abs(), atol=1e-5)
    assert not any(t.is_complex() for t in res.values())
    res["magnitude"].sum().backward()
    assert x.grad is not None


def test_fft_round_trip_with_imag_port():
    x = torch.randn(4, 12)
    spec = FFTNode().execute({"tensor": x}, {"op": "fft"})
    back = FFTNode().execute({"tensor": spec["real"], "imag": spec["imag"]}, {"op": "ifft"})
    assert torch.allclose(back["real"], x, atol=1e-5)
    assert torch.allclose(back["imag"], torch.zeros_like(x), atol=1e-5)


@pytest.mark.parametrize("length", [10, 11])
def test_rfft_irfft_round_trip(length):
    x = torch.randn(3, length, dtype=torch.float64)
    half = FFTNode().execute({"tensor": x}, {"op": "rfft"})
    assert half["real"].shape == (3, length // 2 + 1)
    back = FFTNode().execute({"tensor": half["real"], "imag": half["imag"]}, {"op": "irfft", "n": str(length)})
    assert torch.allclose(back["real"], x)
    assert torch.equal(back["imag"], torch.zeros_like(x))


def test_fft_accepts_complex_tensor():
    z = torch.randn(8, dtype=torch.complex64)
    res = FFTNode().execute({"tensor": z}, {})
    assert torch.allclose(res["real"], torch.fft.fft(z).real, atol=1e-5)


@pytest.mark.parametrize("inputs,params,msg", [
    ({"tensor": torch.ones(4)}, {"op": "dct"}, "op must be one of"),
    ({"tensor": torch.ones(4)}, {"norm": "x"}, "norm must be one of"),
    ({"tensor": torch.ones(4)}, {"dim": 2}, "dim 2 is out of range"),
    ({"tensor": torch.ones(4), "imag": torch.ones(5)}, {}, r"imag \(5,\) must have the same shape"),
    ({"tensor": torch.ones(4), "imag": torch.ones(4)}, {"op": "rfft"}, "rfft takes a real signal"),
    ({"tensor": torch.ones(4)}, {"n": "0"}, "n"),
])
def test_fft_errors(inputs, params, msg):
    with pytest.raises(ValueError, match=f"FFT: .*{msg}"):
        FFTNode().execute(inputs, params)


# ---- review fixes (round 7, report 6) ---------------------------------------

def test_kron_guard_counts_unequal_ranks():
    """The guard multiplied only the overlapping dims: (10000, 100) x (10000,) slipped through."""
    a = torch.empty(10000, 100)
    b = torch.empty(10000)
    with pytest.raises(ValueError, match="Kron: .*too large"):
        KronNode().execute({"tensor_a": a, "tensor_b": b}, {})
    with pytest.raises(ValueError, match="Kron: .*too large"):
        KronNode().execute({"tensor_a": torch.empty(50_000_001), "tensor_b": torch.tensor(2.0)}, {})


def test_solve_keeps_a_complex_rhs():
    a = torch.eye(2, dtype=torch.float64)
    b = torch.tensor([[1 + 2j, 2 + 3j], [3 + 4j, 4 + 5j]], dtype=torch.complex128)
    for mode in ("exact", "least_squares"):
        out = SolveNode().execute({"a": a, "b": b}, {"mode": mode})["tensor"]
        assert out.dtype == torch.complex128
        assert torch.allclose(out, b)


def test_solve_promotes_float32_a_with_float64_b():
    out = SolveNode().execute({"a": torch.eye(2), "b": torch.tensor([1e-40, 1.0], dtype=torch.float64)}, {})["tensor"]
    assert out.dtype == torch.float64 and out[0].item() == 1e-40


@pytest.mark.parametrize("mode", ["exact", "least_squares"])
def test_solve_batched_rhs_vectors(mode):
    a = torch.eye(3).repeat(2, 1, 1) * 2
    b = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    out = SolveNode().execute({"a": a, "b": b}, {"mode": mode})["tensor"]
    assert out.shape == (2, 3)
    assert torch.allclose(out, torch.linalg.solve(a, b))


def test_solve_scalar_rhs_message():
    with pytest.raises(ValueError, match="Solve: b is a scalar"):
        SolveNode().execute({"a": torch.eye(2), "b": torch.tensor(1.0)}, {})


def test_determinant_complex_in_both_modes():
    x = torch.diag(torch.tensor([1j, 1 + 0j]))
    plain = DeterminantNode().execute({"tensor": x}, {})
    assert torch.allclose(plain["tensor"], torch.tensor(1j))
    assert torch.allclose(plain["sign"], torch.tensor(1j))
    logged = DeterminantNode().execute({"tensor": x}, {"log": True})
    assert torch.allclose(logged["sign"], torch.tensor(1j))


def test_determinant_sign_survives_underflow():
    x = torch.eye(50) * 0.01
    plain = DeterminantNode().execute({"tensor": x}, {})
    assert plain["tensor"].item() == 0.0
    assert plain["sign"].item() == 1.0
    neg = x.clone()
    neg[0, 0] = -0.01
    assert DeterminantNode().execute({"tensor": neg}, {})["sign"].item() == -1.0
    assert DeterminantNode().execute({"tensor": torch.zeros(2, 2)}, {})["sign"].item() == 0.0


def test_trace_is_exact_for_integers():
    out = TraceNode().execute({"tensor": torch.tensor([[16777217, 5], [6, 1]])}, {})["tensor"]
    assert out.dtype == torch.int64 and out.item() == 16777218


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_zero_vectors_stay_finite_in_low_precision(dtype):
    z = torch.zeros(2, 3, dtype=dtype, requires_grad=True)
    out = LpNormalizeNode().execute({"tensor": z}, {})["tensor"]
    assert out.dtype == dtype and torch.equal(out.float(), torch.zeros(2, 3))
    out.sum().backward()
    # d/dx of x / eps at x = 0 is 1 / eps = 1e12, past float16's range: the
    # gradient is the float32 one cast back (inf in float16), never NaN.
    assert not torch.isnan(z.grad.float()).any()
    if dtype != torch.float16:
        assert torch.isfinite(z.grad.float()).all()
    z2 = torch.zeros(2, 3, dtype=dtype, requires_grad=True)
    cos = PairedCosineSimilarityNode().execute(
        {"tensor_a": z2, "tensor_b": torch.ones(2, 3, dtype=dtype)}, {})["tensor"]
    assert cos.dtype == dtype and torch.equal(cos.float(), torch.zeros(2))
    cos.sum().backward()
    assert not torch.isnan(z2.grad.float()).any()
    if dtype != torch.float16:
        assert torch.isfinite(z2.grad.float()).all()


def test_half_precision_normalize_matches_float32():
    x = torch.randn(4, 8)
    out = LpNormalizeNode().execute({"tensor": x.half()}, {})["tensor"]
    assert torch.allclose(out.float(), F.normalize(x), atol=2e-3)


@pytest.mark.parametrize("node,params", [
    (LpNormalizeNode, {"eps": 0.0}),
    (PairedCosineSimilarityNode, {"eps": 0.0}),
])
def test_eps_must_be_above_zero(node, params):
    inputs = {"tensor": torch.zeros(2, 3)} if node is LpNormalizeNode else {
        "tensor_a": torch.zeros(2, 3), "tensor_b": torch.ones(2, 3)}
    with pytest.raises(ValueError, match="eps must be above 0"):
        node().execute(inputs, params)


def test_cosine_dim_counts_in_the_broadcast_shape():
    a, b = torch.randn(2, 3, 4), torch.randn(3, 4)
    out = PairedCosineSimilarityNode().execute({"tensor_a": a, "tensor_b": b}, {"dim": 2})["tensor"]
    assert torch.allclose(out, F.cosine_similarity(a, b, dim=2))
    with pytest.raises(ValueError, match="dim 3 is out of range"):
        PairedCosineSimilarityNode().execute({"tensor_a": a, "tensor_b": b}, {"dim": 3})


def test_cosine_formula_bounds_each_norm():
    a = torch.tensor([1e-5])
    out = PairedCosineSimilarityNode().execute({"tensor_a": a, "tensor_b": a.clone()}, {"dim": 0})["tensor"]
    assert torch.allclose(out, torch.tensor(1.0))
    assert "\\max(\\|a\\|, \\epsilon) \\max(\\|b\\|, \\epsilon)" in PairedCosineSimilarityNode.DETAILS


@pytest.mark.parametrize("node", [PairwiseDistanceNode, CdistNode, PairedCosineSimilarityNode])
def test_distance_nodes_refuse_complex(node):
    with pytest.raises(ValueError, match="complex tensors are not supported"):
        node().execute({"tensor_a": torch.zeros(1, 2), "tensor_b": torch.tensor([[0, 3j]])}, {})


def test_distance_nodes_promote_to_the_wider_dtype():
    a = torch.zeros(1, 1)
    b = torch.tensor([[1e-50]], dtype=torch.float64)
    out = CdistNode().execute({"tensor_a": a, "tensor_b": b}, {})["tensor"]
    assert out.dtype == torch.float64 and out.item() == 1e-50
    out = PairwiseDistanceNode().execute({"tensor_a": a, "tensor_b": b}, {"eps": 0.0})["tensor"]
    assert out.dtype == torch.float64 and out.item() == 1e-50


def test_tensordot_broadcasts_size_one_contractions():
    a, b = torch.randn(2, 1), torch.randn(3, 4)
    out = TensordotNode().execute({"tensor_a": a, "tensor_b": b}, {"dims": 1})["tensor"]
    assert torch.allclose(out, torch.tensordot(a, b, dims=1))
    out = TensordotNode().execute({"tensor_a": a, "tensor_b": b}, {"dims_a": "1", "dims_b": "0"})["tensor"]
    assert torch.allclose(out, torch.tensordot(a, b, dims=([1], [0])))
    with pytest.raises(ValueError, match="Tensordot"):
        TensordotNode().execute({"tensor_a": torch.ones(2, 2), "tensor_b": b}, {"dims": 1})


def test_einsum_accepts_an_empty_equation_for_a_scalar():
    out = EinsumNode().execute({"tensor_a": torch.tensor(2.0)}, {"equation": ""})["tensor"]
    assert torch.equal(out, torch.tensor(2.0))
    with pytest.raises(ValueError, match="Einsum: equation None"):
        EinsumNode().execute({"tensor_a": torch.tensor(2.0)}, {})


# --- Outer and Cdist refuse a result no machine here can hold ----------------


def test_outer_refuses_a_result_above_the_allocation_limit():
    """200,000 x 200,000 float32 values is 149 GB. torch.outer would try."""
    import torch

    from app.nodes.tensor_ops.outer_node import OuterNode

    # expand() makes a long vector without allocating it.
    long = torch.ones(1).expand(200_000)
    with pytest.raises(ValueError, match=r"Outer: .*40,000,000,000 values.*at most 4 GB"):
        OuterNode().execute({"tensor_a": long, "tensor_b": long}, {})
    out = OuterNode().execute({"tensor_a": torch.tensor([1.0, 2.0]), "tensor_b": torch.tensor([3.0, 4.0, 5.0])}, {})
    assert out["tensor"].tolist() == [[3.0, 4.0, 5.0], [6.0, 8.0, 10.0]]


def test_cdist_refuses_a_result_above_the_allocation_limit():
    import torch

    from app.nodes.tensor_ops.cdist_node import CdistNode

    rows = torch.ones(1, 1).expand(200_000, 1)
    with pytest.raises(ValueError, match=r"Cdist: .*40,000,000,000 values.*at most 4 GB"):
        CdistNode().execute({"tensor_a": rows, "tensor_b": rows}, {"p": 2.0})
    out = CdistNode().execute({"tensor_a": torch.zeros(2, 3), "tensor_b": torch.ones(4, 3)}, {"p": 1.0})
    assert out["tensor"].shape == (2, 4) and float(out["tensor"][0, 0]) == 3.0
