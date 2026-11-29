"""Tests for Sort, TopK, MoveDim and Unflatten."""

from __future__ import annotations

import pytest
import torch

from app.nodes.tensor_ops.move_dim_node import MoveDimNode
from app.nodes.tensor_ops.sort_node import SortNode
from app.nodes.tensor_ops.topk_node import TopKNode
from app.nodes.tensor_ops.unflatten_node import UnflattenNode

SHAPES = [(4, 6), (2, 3, 6)]


def _x(shape, grad=False):
    g = torch.Generator().manual_seed(0)
    return torch.randn(*shape, generator=g, requires_grad=grad)


def _run(cls, x, **params):
    return cls().execute({"tensor": x}, params)


@pytest.mark.parametrize("cls", [SortNode, TopKNode, MoveDimNode, UnflattenNode])
def test_metadata(cls):
    assert cls.CATEGORY == "Tensor Operations" and cls.DETAILS and cls.KEYWORDS


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("descending", [False, True])
def test_sort_matches_torch(shape, descending):
    x = _x(shape)
    out = _run(SortNode, x, dim=0, descending=descending)
    v, i = torch.sort(x, dim=0, descending=descending, stable=True)
    assert torch.equal(out["values"], v) and torch.equal(out["indices"], i)
    assert torch.equal(out["indices"], torch.argsort(x, dim=0, descending=descending, stable=True))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("largest", [True, False])
def test_topk_matches_torch(shape, largest):
    x = _x(shape)
    out = _run(TopKNode, x, k=3, dim=-1, largest=largest)
    v, i = torch.topk(x, 3, dim=-1, largest=largest)
    assert torch.equal(out["values"], v) and torch.equal(out["indices"], i)


def test_sort_topk_grad_and_errors():
    x = _x((2, 5), grad=True)
    (_run(SortNode, x)["values"].sum() + _run(TopKNode, x, k=2)["values"].sum()).backward()
    assert x.grad.sum() == 10 + 4
    with pytest.raises(ValueError, match="k=6 is larger"):
        _run(TopKNode, x, k=6)
    with pytest.raises(ValueError, match="dim=3 is out of range"):
        _run(SortNode, x, dim=3)
    assert _run(TopKNode, torch.zeros(3, 0), k=0, dim=-1)["values"].shape == (3, 0)


@pytest.mark.parametrize("shape", SHAPES)
def test_movedim_matches_torch(shape):
    x = _x(shape)
    assert torch.equal(_run(MoveDimNode, x, source=-1, destination=0)["tensor"], torch.movedim(x, -1, 0))


def test_movedim_grad_and_error():
    x = _x((2, 3, 4), grad=True)
    (_run(MoveDimNode, x, source=0, destination=-1)["tensor"] * torch.arange(24.0).reshape(3, 4, 2)).sum().backward()
    assert torch.equal(x.grad, torch.arange(24.0).reshape(3, 4, 2).movedim(-1, 0))
    with pytest.raises(ValueError, match="destination=3 is out of range"):
        _run(MoveDimNode, x, source=0, destination=3)


@pytest.mark.parametrize("shape, dim, sizes", [((4, 6), 1, "2,3"), ((2, 3, 6), -1, "3,-1")])
def test_unflatten_matches_torch(shape, dim, sizes):
    x = _x(shape)
    expected = torch.unflatten(x, dim, [int(s) for s in sizes.split(",")])
    assert torch.equal(_run(UnflattenNode, x, dim=dim, sizes=sizes)["tensor"], expected)


def test_unflatten_grad_and_errors():
    x = _x((2, 6), grad=True)
    _run(UnflattenNode, x, dim=1, sizes="2,3")["tensor"].sum().backward()
    assert x.grad.eq(1).all()
    with pytest.raises(ValueError, match="do not multiply to 6"):
        _run(UnflattenNode, x, dim=1, sizes="4,2")
    with pytest.raises(ValueError, match="at most one -1"):
        _run(UnflattenNode, x, dim=1, sizes="-1,-1")
