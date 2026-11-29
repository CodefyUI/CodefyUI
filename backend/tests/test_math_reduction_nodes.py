"""Reduction nodes: Sum, Max, Min, Prod, Std, Var, Any, All, LogSumExp,
CumSum, CumProd, Argmin. ``dim`` is spelled as Mean spells it."""

from __future__ import annotations

import pytest
import torch

from app.nodes.tensor_ops.all_node import AllNode
from app.nodes.tensor_ops.any_node import AnyNode
from app.nodes.tensor_ops.argmax_node import ArgmaxNode
from app.nodes.tensor_ops.argmin_node import ArgminNode
from app.nodes.tensor_ops.cumprod_node import CumProdNode
from app.nodes.tensor_ops.cumsum_node import CumSumNode
from app.nodes.tensor_ops.logsumexp_node import LogSumExpNode
from app.nodes.tensor_ops.max_node import MaxNode
from app.nodes.tensor_ops.mean_node import MeanNode
from app.nodes.tensor_ops.min_node import MinNode
from app.nodes.tensor_ops.prod_node import ProdNode
from app.nodes.tensor_ops.std_node import StdNode
from app.nodes.tensor_ops.sum_node import SumNode
from app.nodes.tensor_ops.var_node import VarNode


def _x(shape, seed=0):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _run(node_cls, t, **params):
    return node_cls().execute({"tensor": t}, params)


def test_dim_params_match_mean():
    mean = {p.name: (p.param_type, p.default) for p in MeanNode.define_params()}
    for cls in (SumNode, MaxNode, MinNode, ProdNode, StdNode, VarNode, AnyNode, AllNode, LogSumExpNode):
        own = {p.name: (p.param_type, p.default) for p in cls.define_params()}
        assert own["dim"] == mean["dim"] and own["keepdim"] == mean["keepdim"]


SIMPLE = [
    (SumNode, torch.sum), (LogSumExpNode, torch.logsumexp),
    (AnyNode, lambda t, dim, keepdim: torch.any(t > 0, dim=dim, keepdim=keepdim)),
    (AllNode, lambda t, dim, keepdim: torch.all(t > 0, dim=dim, keepdim=keepdim)),
]


@pytest.mark.parametrize("node_cls,fn", SIMPLE)
@pytest.mark.parametrize("shape,dim,dims", [((3, 4), "-1", (-1,)), ((2, 3, 4), "0,2", (0, 2))])
@pytest.mark.parametrize("keepdim", [False, True])
def test_simple_reductions_match_torch(node_cls, fn, shape, dim, dims, keepdim):
    x = _x(shape)
    inp = (x > 0) if node_cls in (AnyNode, AllNode) else x
    out = _run(node_cls, inp, dim=dim, keepdim=keepdim)["tensor"]
    assert torch.allclose(out.float(), fn(x, dim=dims, keepdim=keepdim).float())


@pytest.mark.parametrize("node_cls", [SumNode, ProdNode, AnyNode, AllNode, LogSumExpNode, MaxNode, MinNode])
def test_blank_dim_reduces_everything(node_cls):
    x = _x((2, 3)).abs() + 0.5
    out = _run(node_cls, x, dim="")["tensor"]
    assert out.shape == ()
    kept = _run(node_cls, x, dim="", keepdim=True)["tensor"]
    assert kept.shape == (1, 1)


@pytest.mark.parametrize("shape,dim", [((3, 4), "1"), ((2, 3, 4), "0,2")])
def test_prod_matches_torch(shape, dim):
    x = _x(shape)
    out = _run(ProdNode, x, dim=dim)["tensor"]
    expected = x
    for d in sorted((int(v) for v in dim.split(",")), reverse=True):
        expected = expected.prod(dim=d)
    assert torch.allclose(out, expected)
    assert torch.allclose(_run(ProdNode, x, dim="")["tensor"], x.prod())


def test_reduction_dtypes_over_bool_and_int():
    b = torch.tensor([[True, False, True], [True, True, True]])
    assert _run(SumNode, b, dim="1")["tensor"].tolist() == [2, 3]
    assert _run(SumNode, b, dim="1")["tensor"].dtype == torch.int64
    assert _run(ProdNode, b, dim="1")["tensor"].tolist() == [0, 1]
    assert _run(AnyNode, torch.tensor([0, 2]), dim="")["tensor"].dtype == torch.bool
    assert _run(AllNode, b, dim="1")["tensor"].tolist() == [False, True]
    i = torch.tensor([[1, 5], [7, 2]])
    vals = _run(MaxNode, i, dim="1")
    assert vals["tensor"].dtype == torch.int64 and vals["tensor"].tolist() == [5, 7]
    assert _run(StdNode, i, dim="")["tensor"].dtype == torch.float32
    assert _run(LogSumExpNode, i, dim="1")["tensor"].dtype == torch.float32
    assert _run(CumSumNode, b, dim=1)["tensor"].tolist() == [[1, 1, 2], [1, 2, 3]]


@pytest.mark.parametrize("node_cls,fn,afn", [(MaxNode, torch.max, torch.amax), (MinNode, torch.min, torch.amin)])
@pytest.mark.parametrize("shape", [(3, 4), (2, 3, 4)])
def test_max_min_values_and_indices(node_cls, fn, afn, shape):
    x = _x(shape, 1)
    res = _run(node_cls, x, dim="1", keepdim=True)
    ev, ei = fn(x, dim=1, keepdim=True)
    assert torch.equal(res["tensor"], ev) and torch.equal(res["indices"], ei)
    multi = _run(node_cls, x, dim="0,1")
    assert torch.equal(multi["tensor"], afn(x, dim=(0, 1))) and multi["indices"] is None
    whole = _run(node_cls, x, dim="")
    assert whole["tensor"] == fn(x) and x.flatten()[whole["indices"]] == fn(x)


def test_max_gradient_and_empty():
    x = _x((3, 4)).requires_grad_()
    _run(MaxNode, x, dim="1")["tensor"].sum().backward()
    assert x.grad.sum() == 3
    with pytest.raises(ValueError, match="Max: the tensor is empty"):
        _run(MaxNode, torch.empty(0), dim="")


@pytest.mark.parametrize("node_cls,fn", [(StdNode, torch.std), (VarNode, torch.var)])
@pytest.mark.parametrize("shape,dim,dims", [((5, 4), "0", (0,)), ((2, 3, 4), "1,2", (1, 2))])
@pytest.mark.parametrize("correction", [0, 1])
def test_std_var_match_torch(node_cls, fn, shape, dim, dims, correction):
    x = _x(shape, 2)
    out = _run(node_cls, x, dim=dim, correction=correction)["tensor"]
    assert torch.allclose(out, fn(x, dim=dims, correction=correction))


def test_std_var_unbiased_alias_single_element_and_grad():
    x = _x((6,), 3)
    assert torch.allclose(_run(VarNode, x, dim="", unbiased=False)["tensor"], x.var(correction=0))
    with pytest.raises(ValueError, match="Std: 1 element\\(s\\) per slice with correction=1"):
        _run(StdNode, torch.tensor([3.0]), dim="")
    assert _run(StdNode, torch.tensor([3.0]), dim="", correction=0)["tensor"] == 0
    with pytest.raises(ValueError, match="Var: correction must be"):
        _run(VarNode, x, correction=-1)
    y = x.clone().requires_grad_()
    _run(StdNode, y, dim="")["tensor"].backward()
    assert y.grad is not None


@pytest.mark.parametrize("node_cls,fn", [(CumSumNode, torch.cumsum), (CumProdNode, torch.cumprod)])
@pytest.mark.parametrize("shape,dim", [((5,), 0), ((2, 3, 4), 1)])
def test_cumulative_match_torch(node_cls, fn, shape, dim):
    x = _x(shape, 4).requires_grad_()
    out = _run(node_cls, x, dim=dim)["tensor"]
    assert torch.allclose(out, fn(x, dim=dim))
    out.sum().backward()
    assert x.grad is not None


@pytest.mark.parametrize("node_cls", [SumNode, CumSumNode, StdNode])
def test_bad_dim_is_named(node_cls):
    dim = 3 if node_cls is CumSumNode else "3"
    with pytest.raises(ValueError, match="dim 3 is out of range"):
        _run(node_cls, torch.ones(2, 2), dim=dim)


def test_logsumexp_gradient_and_large_values():
    x = torch.tensor([1000.0, 1000.0], requires_grad=True)
    out = _run(LogSumExpNode, x, dim="")["tensor"]
    assert torch.isfinite(out)
    out.backward()
    assert torch.allclose(x.grad, torch.tensor([0.5, 0.5]), atol=1e-3)


def test_argmin_mirrors_argmax():
    assert [(p.name, p.param_type, p.default) for p in ArgminNode.define_params()] == \
        [(p.name, p.param_type, p.default) for p in ArgmaxNode.define_params()]
    for shape in [(3, 4), (2, 3, 4)]:
        x = _x(shape, 5)
        assert torch.equal(_run(ArgminNode, x, dim=1)["tensor"], torch.argmin(x, dim=1))
        assert torch.equal(_run(ArgminNode, x, dim=-1, keepdim=True)["tensor"], torch.argmin(x, dim=-1, keepdim=True))
