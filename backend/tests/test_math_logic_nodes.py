"""Comparison and logic nodes: Compare, Where, LogicalOp, IsFinite,
NanToNum, plus LogSoftmax."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from app.nodes.tensor_ops.compare_node import CompareNode
from app.nodes.tensor_ops.is_finite_node import IsFiniteNode
from app.nodes.tensor_ops.log_softmax_node import LogSoftmaxNode
from app.nodes.tensor_ops.logical_op_node import LogicalOpNode
from app.nodes.tensor_ops.nan_to_num_node import NanToNumNode
from app.nodes.tensor_ops.where_node import WhereNode


def _x(shape, seed=0):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("op", ["eq", "ne", "gt", "ge", "lt", "le"])
@pytest.mark.parametrize("sa,sb", [((3, 4), (3, 4)), ((2, 3, 4), (4,))])
def test_compare_matches_torch(op, sa, sb):
    a = torch.randint(0, 3, sa, generator=torch.Generator().manual_seed(1))
    b = torch.randint(0, 3, sb, generator=torch.Generator().manual_seed(2))
    out = CompareNode().execute({"tensor_a": a, "tensor_b": b}, {"op": op})["tensor"]
    assert out.dtype == torch.bool and torch.equal(out, getattr(torch, op)(a, b))
    scalar = CompareNode().execute({"tensor_a": a, "tensor_b": None}, {"op": op, "value": 1.0})["tensor"]
    assert scalar.dtype == torch.bool and torch.equal(scalar, getattr(torch, op)(a, 1.0))


def test_compare_errors():
    with pytest.raises(ValueError, match="Compare: op must be one of"):
        CompareNode().execute({"tensor_a": torch.ones(2)}, {"op": ">"})
    with pytest.raises(ValueError, match="cannot be broadcast"):
        CompareNode().execute({"tensor_a": torch.ones(2), "tensor_b": torch.ones(3)}, {"op": "eq"})


@pytest.mark.parametrize("shape", [(3, 4), (2, 3, 4)])
def test_where_matches_torch_and_grad(shape):
    a = _x(shape, 3).requires_grad_()
    b = _x(shape[-1:], 4).requires_grad_()
    cond = _x(shape, 5) > 0
    out = WhereNode().execute({"condition": cond, "tensor_a": a, "tensor_b": b}, {})["tensor"]
    assert torch.equal(out, torch.where(cond, a, b))
    out.sum().backward()
    assert torch.equal(a.grad, cond.float())
    int_cond = WhereNode().execute({"condition": torch.tensor([0, 2]), "tensor_a": torch.ones(2),
                                    "tensor_b": torch.zeros(2)}, {})["tensor"]
    assert int_cond.tolist() == [0.0, 1.0]
    with pytest.raises(ValueError, match="Where: condition"):
        WhereNode().execute({"condition": torch.ones(3, dtype=torch.bool), "tensor_a": torch.ones(2),
                             "tensor_b": torch.ones(2)}, {})


@pytest.mark.parametrize("op", ["and", "or", "xor"])
@pytest.mark.parametrize("sa,sb", [((4,), (4,)), ((2, 4), (4,))])
def test_logical_matches_torch(op, sa, sb):
    a = _x(sa, 6) > 0
    b = torch.randint(0, 2, sb, generator=torch.Generator().manual_seed(7))
    out = LogicalOpNode().execute({"tensor_a": a, "tensor_b": b}, {"op": op})["tensor"]
    assert out.dtype == torch.bool and torch.equal(out, getattr(torch, f"logical_{op}")(a, b))


def test_logical_not_and_errors():
    out = LogicalOpNode().execute({"tensor_a": torch.tensor([0.0, 2.0])}, {"op": "not"})["tensor"]
    assert out.tolist() == [True, False]
    with pytest.raises(ValueError, match="LogicalOp: op 'and' needs the tensor_b input"):
        LogicalOpNode().execute({"tensor_a": torch.ones(2)}, {"op": "and"})
    with pytest.raises(ValueError, match="LogicalOp: op must be one of"):
        LogicalOpNode().execute({"tensor_a": torch.ones(2)}, {"op": "nand"})


@pytest.mark.parametrize("check,fn", [("finite", torch.isfinite), ("nan", torch.isnan), ("inf", torch.isinf)])
@pytest.mark.parametrize("shape", [(6,), (2, 3)])
def test_is_finite_matches_torch(check, fn, shape):
    x = torch.tensor([1.0, float("nan"), float("inf"), -float("inf"), 0.0, -2.0]).reshape(shape)
    out = IsFiniteNode().execute({"tensor": x}, {"check": check})["tensor"]
    assert out.dtype == torch.bool and torch.equal(out, fn(x))


def test_is_finite_int_and_bad_check():
    assert IsFiniteNode().execute({"tensor": torch.tensor([1, 2])}, {})["tensor"].all()
    with pytest.raises(ValueError, match="IsFinite: check must be one of"):
        IsFiniteNode().execute({"tensor": torch.ones(1)}, {"check": "zero"})


@pytest.mark.parametrize("shape", [(4,), (2, 2)])
def test_nan_to_num_matches_torch(shape):
    x = torch.tensor([float("nan"), float("inf"), -float("inf"), 1.5]).reshape(shape)
    out = NanToNumNode().execute({"tensor": x}, {})["tensor"]
    assert torch.equal(out, torch.nan_to_num(x, nan=0.0))
    out = NanToNumNode().execute({"tensor": x}, {"nan": -1.0, "use_posinf": True, "posinf": 9.0,
                                                 "use_neginf": True, "neginf": -9.0})["tensor"]
    assert torch.equal(out, torch.nan_to_num(x, nan=-1.0, posinf=9.0, neginf=-9.0))


def test_nan_to_num_grad_and_error():
    x = torch.tensor([float("nan"), 2.0], requires_grad=True)
    NanToNumNode().execute({"tensor": x}, {})["tensor"].sum().backward()
    assert x.grad.tolist() == [0.0, 1.0]
    with pytest.raises(ValueError, match="NanToNum: nan must be a number"):
        NanToNumNode().execute({"tensor": x}, {"nan": "zero"})


@pytest.mark.parametrize("shape,dim", [((3, 5), -1), ((2, 3, 4), 1)])
def test_log_softmax_matches_torch_and_grad(shape, dim):
    x = _x(shape, 8).requires_grad_()
    out = LogSoftmaxNode().execute({"tensor": x}, {"dim": dim})["tensor"]
    assert torch.allclose(out, F.log_softmax(x, dim=dim))
    out[..., 0].sum().backward()
    assert x.grad is not None


def test_log_softmax_int_and_bad_dim():
    out = LogSoftmaxNode().execute({"tensor": torch.tensor([1, 2])}, {"dim": 0})["tensor"]
    assert out.dtype == torch.float32
    with pytest.raises(ValueError, match="LogSoftmax: dim 2 is out of range"):
        LogSoftmaxNode().execute({"tensor": torch.ones(2)}, {"dim": 2})
