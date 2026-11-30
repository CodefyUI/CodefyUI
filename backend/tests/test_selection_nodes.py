"""Tests for Unique, NonZero and Bincount (not differentiable, so no grad test;
each detaches its input and the check below asserts that)."""

from __future__ import annotations

import pytest
import torch

from app.nodes.tensor_ops.bincount_node import BincountNode
from app.nodes.tensor_ops.nonzero_node import NonZeroNode
from app.nodes.tensor_ops.unique_node import UniqueNode


@pytest.mark.parametrize("cls", [UniqueNode, NonZeroNode, BincountNode])
def test_metadata(cls):
    assert cls.CATEGORY == "Tensor Operations" and cls.DETAILS and cls.KEYWORDS


@pytest.mark.parametrize("x", [torch.tensor([3, 1, 3, 2, 1, 3]), torch.tensor([[1.5, 0.0], [1.5, -2.0]])])
def test_unique_matches_torch(x):
    out = UniqueNode().execute({"tensor": x}, {})
    v, inv, c = torch.unique(x, sorted=True, return_inverse=True, return_counts=True)
    assert torch.equal(out["values"], v) and torch.equal(out["counts"], c) and torch.equal(out["inverse"], inv)
    assert torch.equal(out["values"][out["inverse"]], x)


def test_unique_empty_and_grad_input():
    out = UniqueNode().execute({"tensor": torch.zeros(0)}, {})
    assert out["values"].numel() == 0
    x = torch.tensor([1.0, 1.0], requires_grad=True)
    assert not UniqueNode().execute({"tensor": x}, {})["values"].requires_grad


@pytest.mark.parametrize("x", [torch.tensor([0, 2, 0, 5]), torch.tensor([[True, False], [False, True]])])
def test_nonzero_matches_torch(x):
    assert torch.equal(NonZeroNode().execute({"tensor": x}, {})["tensor"], torch.nonzero(x))


def test_nonzero_empty_and_scalar():
    assert NonZeroNode().execute({"tensor": torch.zeros(2, 3)}, {})["tensor"].shape == (0, 2)
    # A scalar works as in torch.nonzero: (1, 0) when it is nonzero.
    assert NonZeroNode().execute({"tensor": torch.tensor(1.0)}, {})["tensor"].shape == (1, 0)


@pytest.mark.parametrize("x, minlength", [(torch.tensor([0, 1, 1, 4]), 0), (torch.tensor([2, 2]), 5)])
def test_bincount_matches_torch(x, minlength):
    got = BincountNode().execute({"tensor": x}, {"minlength": minlength})["tensor"]
    assert torch.equal(got, torch.bincount(x, minlength=minlength))


def test_bincount_errors():
    with pytest.raises(ValueError, match="integer tensor"):
        BincountNode().execute({"tensor": torch.tensor([0.0, 1.0])}, {})
    with pytest.raises(ValueError, match="must be 1-D"):
        BincountNode().execute({"tensor": torch.zeros(2, 2, dtype=torch.long)}, {})
    with pytest.raises(ValueError, match="0 or more"):
        BincountNode().execute({"tensor": torch.tensor([-1, 2])}, {})
    assert BincountNode().execute({"tensor": torch.zeros(0, dtype=torch.long)}, {"minlength": 3})["tensor"].tolist() == [0, 0, 0]
