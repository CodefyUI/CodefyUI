"""Tests for Arange, Linspace, RandomTensor, TensorLike and OneHot."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from app.nodes.tensor_ops.arange_node import ArangeNode
from app.nodes.tensor_ops.linspace_node import LinspaceNode
from app.nodes.tensor_ops.one_hot_node import OneHotNode
from app.nodes.tensor_ops.random_tensor_node import RandomTensorNode
from app.nodes.tensor_ops.tensor_like_node import TensorLikeNode

CTX = SimpleNamespace(device="cpu")


def _make(cls, **params):
    return cls().execute({}, params, context=CTX)["tensor"]


def _like(x, **params):
    return TensorLikeNode().execute({"tensor": x}, params)["tensor"]


@pytest.mark.parametrize("cls", [ArangeNode, LinspaceNode, RandomTensorNode, TensorLikeNode, OneHotNode])
def test_metadata(cls):
    assert cls.CATEGORY == "Tensor Operations" and cls.DETAILS and cls.KEYWORDS


@pytest.mark.parametrize("start, end, step", [(0, 5, 1), (2.0, -1.0, -0.5), (0, 1, 0.3)])
def test_arange_matches_torch(start, end, step):
    assert torch.equal(_make(ArangeNode, start=start, end=end, step=step), torch.arange(start, end, step, dtype=torch.float32))
    if all(float(v).is_integer() for v in (start, end, step)):
        got = _make(ArangeNode, start=start, end=end, step=step, dtype="int64")
        assert got.dtype == torch.int64 and torch.equal(got, torch.arange(start, end, step))


def test_arange_errors_and_empty():
    assert _make(ArangeNode, start=3, end=3).numel() == 0
    with pytest.raises(ValueError, match="step must not be 0"):
        _make(ArangeNode, step=0)
    with pytest.raises(ValueError, match="negative step"):
        _make(ArangeNode, start=5, end=0, step=1)


@pytest.mark.parametrize("start, end, steps", [(0, 1, 5), (-2.0, 3.0, 11), (1, 1, 1)])
def test_linspace_matches_torch(start, end, steps):
    assert torch.equal(_make(LinspaceNode, start=start, end=end, steps=steps), torch.linspace(start, end, steps))


def test_linspace_errors():
    assert _make(LinspaceNode, steps=0).shape == (0,)
    with pytest.raises(ValueError, match="steps"):
        _make(LinspaceNode, steps=-1)


@pytest.mark.parametrize("shape", ["2,3", "4,1,5"])
def test_random_tensor_matches_torch_under_a_seed(shape):
    dims = tuple(int(s) for s in shape.split(","))
    torch.manual_seed(7)
    got = _make(RandomTensorNode, shape=shape, distribution="randn", low=1.0, high=2.0)
    torch.manual_seed(7)
    assert torch.equal(got, 1.0 + 2.0 * torch.randn(*dims))
    torch.manual_seed(7)
    got = _make(RandomTensorNode, shape=shape, distribution="rand", low=-1, high=1)
    torch.manual_seed(7)
    assert torch.equal(got, -1 + 2 * torch.rand(*dims))
    torch.manual_seed(7)
    got = _make(RandomTensorNode, shape=shape, distribution="randint", low=0, high=10)
    torch.manual_seed(7)
    assert torch.equal(got, torch.randint(0, 10, dims)) and got.dtype == torch.int64


def test_random_tensor_reproducible_and_errors():
    torch.manual_seed(3)
    a = _make(RandomTensorNode, shape="8")
    torch.manual_seed(3)
    assert torch.equal(a, _make(RandomTensorNode, shape="8"))
    with pytest.raises(ValueError, match="must be larger than low"):
        _make(RandomTensorNode, distribution="rand", low=1, high=1)
    with pytest.raises(ValueError, match="whole numbers"):
        _make(RandomTensorNode, distribution="randint", low=0, high=2.5)
    with pytest.raises(ValueError, match="shape must be"):
        _make(RandomTensorNode, shape="2,x")


@pytest.mark.parametrize("shape", [(2, 3), (4, 1, 5)])
def test_tensor_like_matches_torch(shape):
    x = torch.randn(*shape, dtype=torch.float64)
    assert torch.equal(_like(x), torch.zeros_like(x))
    assert torch.equal(_like(x, fill="ones"), torch.ones_like(x))
    assert torch.equal(_like(x, fill="full", value=2.5), torch.full_like(x, 2.5))
    torch.manual_seed(1)
    got = _like(x, fill="randn")
    torch.manual_seed(1)
    assert torch.equal(got, torch.randn_like(x)) and got.dtype == torch.float64


def test_tensor_like_has_no_grad_link_and_errors():
    x = torch.randn(2, requires_grad=True)
    assert not _like(x, fill="ones").requires_grad
    assert _like(torch.zeros(0, 3)).shape == (0, 3)
    with pytest.raises(ValueError, match="needs a float input"):
        _like(torch.zeros(2, dtype=torch.long), fill="rand")


@pytest.mark.parametrize("labels", [torch.tensor([0, 2, 1]), torch.tensor([[1, 0], [3, 3]])])
def test_one_hot_matches_torch(labels):
    got = OneHotNode().execute({"tensor": labels}, {"num_classes": 4})["tensor"]
    assert torch.equal(got, F.one_hot(labels, 4).float())
    got = OneHotNode().execute({"tensor": labels}, {"num_classes": -1})["tensor"]
    assert torch.equal(got, F.one_hot(labels).float())


def test_one_hot_errors():
    with pytest.raises(ValueError, match="integer tensor"):
        OneHotNode().execute({"tensor": torch.tensor([0.0, 1.0])}, {"num_classes": 2})
    with pytest.raises(ValueError, match="got min 0, max 5"):
        OneHotNode().execute({"tensor": torch.tensor([0, 5])}, {"num_classes": 3})
