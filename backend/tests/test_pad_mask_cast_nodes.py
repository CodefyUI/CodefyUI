"""Tests for Pad, Tril, Triu and Cast."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from app.nodes.tensor_ops.cast_node import CastNode
from app.nodes.tensor_ops.pad_node import PadNode
from app.nodes.tensor_ops.tril_node import TrilNode, TriuNode


def _x(shape, grad=False):
    g = torch.Generator().manual_seed(0)
    return torch.randn(*shape, generator=g, requires_grad=grad)


def _out(cls, x, **params):
    return cls().execute({"tensor": x}, params)["tensor"]


@pytest.mark.parametrize("cls", [PadNode, TrilNode, TriuNode, CastNode])
def test_metadata(cls):
    assert cls.CATEGORY == "Tensor Operations" and cls.DETAILS and cls.KEYWORDS


@pytest.mark.parametrize("shape, pad", [((2, 3, 4), "1,2"), ((1, 2, 5, 6), "1,1,2,0")])
@pytest.mark.parametrize("mode", ["constant", "reflect", "replicate", "circular"])
def test_pad_matches_torch(shape, pad, mode):
    x = _x(shape)
    p = [int(v) for v in pad.split(",")]
    expected = F.pad(x, p, mode="constant", value=0.5) if mode == "constant" else F.pad(x, p, mode=mode)
    assert torch.equal(_out(PadNode, x, pad=pad, mode=mode, value=0.5), expected)


def test_pad_grad_and_crop():
    x = _x((1, 2, 4), grad=True)
    _out(PadNode, x, pad="2,2", mode="reflect").sum().backward()
    assert x.grad is not None and x.grad.sum() == 16.0  # 2 rows x 8 padded entries
    assert _out(PadNode, x.detach(), pad="-1,-1").shape == (1, 2, 2)


@pytest.mark.parametrize("params, msg", [
    ({"pad": "4,0", "mode": "reflect"}, "smaller than the dim"),
    ({"pad": "1"}, "even count"),
    ({"pad": "1,1,1,1,1,1,1,1"}, "only 3"),
    ({"pad": "1,1", "mode": "wrap"}, "mode must be one of"),
    ({"pad": "9,0", "mode": "circular"}, "at most the dim's size"),
])
def test_pad_errors(params, msg):
    with pytest.raises(ValueError, match=msg):
        _out(PadNode, _x((1, 2, 4)), **params)


def test_pad_non_constant_takes_integers_but_not_bool_reflect():
    # torch pads integer tensors in every mode; only bool lacks a
    # reflect / replicate kernel, and that is a clear message.
    out = _out(PadNode, torch.arange(4).reshape(1, 1, 4), pad="1,1", mode="replicate")
    assert out.dtype == torch.long and out.tolist() == [[[0, 0, 1, 2, 3, 3]]]
    with pytest.raises(ValueError, match="replicate padding of a torch.bool"):
        _out(PadNode, torch.zeros(1, 2, 4, dtype=torch.bool), pad="1,1", mode="replicate")


@pytest.mark.parametrize("shape", [(4, 4), (2, 3, 5)])
@pytest.mark.parametrize("diagonal", [0, 1, -1])
def test_tril_triu_match_torch(shape, diagonal):
    x = _x(shape)
    assert torch.equal(_out(TrilNode, x, diagonal=diagonal), torch.tril(x, diagonal))
    assert torch.equal(_out(TriuNode, x, diagonal=diagonal), torch.triu(x, diagonal))


def test_tril_grad_and_error():
    x = _x((3, 3), grad=True)
    _out(TrilNode, x).sum().backward()
    assert torch.equal(x.grad, torch.tril(torch.ones(3, 3)))
    with pytest.raises(ValueError, match="at least 2 dims"):
        _out(TriuNode, torch.zeros(3))


@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "bfloat16", "int64", "int32", "uint8", "bool"])
@pytest.mark.parametrize("shape", [(3,), (2, 4)])
def test_cast_matches_torch(dtype, shape):
    x = _x(shape) * 3
    assert torch.equal(_out(CastNode, x, dtype=dtype), x.to(getattr(torch, dtype)))


def test_cast_grad_and_error():
    x = _x((2, 2), grad=True)
    _out(CastNode, x, dtype="float64").sum().backward()
    assert x.grad.eq(1).all()
    with pytest.raises(ValueError, match="dtype must be one of"):
        _out(CastNode, x, dtype="complex64")
    assert _out(CastNode, torch.zeros(0, 3), dtype="int64").shape == (0, 3)
