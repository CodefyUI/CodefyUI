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


def test_mps_falls_back_to_cpu(monkeypatch):
    """A tensor on MPS is computed on the CPU and moved back (helper level)."""
    from app.nodes.tensor_ops import _linalg_common

    seen = []

    def fake(t):
        seen.append(t.device.type)
        return t * 2

    x = torch.ones(2)
    assert torch.equal(_linalg_common.on_cpu_if_mps(fake, x), x * 2)
    assert seen == ["cpu"]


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
