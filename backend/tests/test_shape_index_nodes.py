"""Tests for the indexing and shape nodes: Slice, Select, IndexSelect,
Gather, Scatter, Transpose, Flip, Roll, Expand, Repeat."""

from __future__ import annotations

import pytest
import torch

from app.nodes.tensor_ops.expand_node import ExpandNode
from app.nodes.tensor_ops.flip_node import FlipNode
from app.nodes.tensor_ops.gather_node import GatherNode
from app.nodes.tensor_ops.index_select_node import IndexSelectNode
from app.nodes.tensor_ops.repeat_node import RepeatNode
from app.nodes.tensor_ops.roll_node import RollNode
from app.nodes.tensor_ops.scatter_node import ScatterNode
from app.nodes.tensor_ops.select_node import SelectNode
from app.nodes.tensor_ops.slice_node import SliceNode
from app.nodes.tensor_ops.transpose_node import TransposeNode

SHAPES = [(4, 5), (2, 3, 6)]
ALL = [SliceNode, SelectNode, IndexSelectNode, GatherNode, ScatterNode,
       TransposeNode, FlipNode, RollNode, ExpandNode, RepeatNode]


def _x(shape, grad=False):
    g = torch.Generator().manual_seed(0)
    return torch.randn(*shape, generator=g, requires_grad=grad)


def _out(node_cls, inputs, **params):
    return node_cls().execute(inputs, params)["tensor"]


@pytest.mark.parametrize("cls", ALL)
def test_metadata(cls):
    assert cls.CATEGORY == "Tensor Operations"
    assert cls.DESCRIPTION and cls.DETAILS
    assert cls.KEYWORDS and all(isinstance(k, str) for k in cls.KEYWORDS)


# -- Slice --------------------------------------------------------------

@pytest.mark.parametrize("shape", SHAPES)
def test_slice_matches_python_indexing(shape):
    x = _x(shape)
    assert torch.equal(_out(SliceNode, {"tensor": x}, slices=":, 1:3"), x[:, 1:3])
    assert torch.equal(_out(SliceNode, {"tensor": x}, slices="all, -2:"), x[:, -2:])
    assert torch.equal(_out(SliceNode, {"tensor": x}, slices="..., ::2"), x[..., ::2])
    assert torch.equal(_out(SliceNode, {"tensor": x}, slices="-1"), x[-1])
    assert torch.equal(_out(SliceNode, {"tensor": x}, slices=":, 0"), x[:, 0])


def test_slice_empty_result_and_grad():
    x = _x((4, 5), grad=True)
    assert _out(SliceNode, {"tensor": x}, slices="3:1").shape == (0, 5)
    _out(SliceNode, {"tensor": x}, slices="1:3, ::2").sum().backward()
    assert x.grad[1:3, ::2].eq(1).all() and x.grad[0].eq(0).all()


@pytest.mark.parametrize("spec, msg", [
    ("::-1", "Flip"), ("a:b", "could not read"), (":, :, :", "lists 3 dims"),
    ("..., ...", "only once"), ("9", "out of bounds"),
])
def test_slice_bad_spec(spec, msg):
    with pytest.raises(ValueError, match=msg):
        _out(SliceNode, {"tensor": torch.zeros(2, 3)}, slices=spec)


# -- Select -------------------------------------------------------------

@pytest.mark.parametrize("shape", SHAPES)
def test_select_matches_torch(shape):
    x = _x(shape)
    assert torch.equal(_out(SelectNode, {"tensor": x}, dim=1, index=0), x[:, 0])
    assert torch.equal(_out(SelectNode, {"tensor": x}, dim=-1, index=-1), x.select(-1, -1))


def test_select_grad_and_errors():
    x = _x((3, 4), grad=True)
    _out(SelectNode, {"tensor": x}, dim=0, index=2).sum().backward()
    assert x.grad[2].eq(1).all() and x.grad[:2].eq(0).all()
    with pytest.raises(ValueError, match="index=4 is out of range"):
        _out(SelectNode, {"tensor": x}, dim=1, index=4)
    with pytest.raises(ValueError, match="dim=2 is out of range"):
        _out(SelectNode, {"tensor": x}, dim=2, index=0)


# -- IndexSelect --------------------------------------------------------

@pytest.mark.parametrize("shape", SHAPES)
def test_index_select_from_param_and_port(shape):
    x = _x(shape)
    idx = torch.tensor([2, 0, 0])
    expected = torch.index_select(x, -1, idx)
    assert torch.equal(_out(IndexSelectNode, {"tensor": x}, dim=-1, indices="2,0,0"), expected)
    assert torch.equal(_out(IndexSelectNode, {"tensor": x, "index": idx}, dim=-1), expected)
    assert torch.equal(_out(IndexSelectNode, {"tensor": x}, dim=0, indices="-1"), x[[-1]])


def test_index_select_grad_empty_and_dtype():
    x = _x((3, 4), grad=True)
    _out(IndexSelectNode, {"tensor": x}, dim=0, indices="1,1").sum().backward()
    assert x.grad[1].eq(2).all()
    empty = _out(IndexSelectNode, {"tensor": x, "index": torch.zeros(0, dtype=torch.long)}, dim=0)
    assert empty.shape == (0, 4)
    with pytest.raises(ValueError, match="integer tensor"):
        _out(IndexSelectNode, {"tensor": x, "index": torch.tensor([0.0, 1.0])}, dim=0)
    with pytest.raises(ValueError, match="out of range"):
        _out(IndexSelectNode, {"tensor": x}, dim=0, indices="3")


# -- Gather / Scatter ---------------------------------------------------

@pytest.mark.parametrize("shape", SHAPES)
def test_gather_matches_torch(shape):
    x = _x(shape)
    g = torch.Generator().manual_seed(1)
    idx = torch.randint(0, shape[-1], shape[:-1] + (2,), generator=g)
    assert torch.equal(_out(GatherNode, {"tensor": x, "index": idx}, dim=-1), torch.gather(x, -1, idx))


def test_gather_grad_and_errors():
    x = _x((2, 3), grad=True)
    idx = torch.tensor([[0], [2]])
    _out(GatherNode, {"tensor": x, "index": idx}, dim=1).sum().backward()
    assert x.grad.tolist() == [[1, 0, 0], [0, 0, 1]]
    with pytest.raises(ValueError, match="integer tensor"):
        _out(GatherNode, {"tensor": x, "index": idx.float()}, dim=1)
    with pytest.raises(ValueError, match="as many dims"):
        _out(GatherNode, {"tensor": x, "index": torch.tensor([0])}, dim=1)
    with pytest.raises(ValueError, match="0..2"):
        _out(GatherNode, {"tensor": x, "index": torch.tensor([[3], [0]])}, dim=1)


@pytest.mark.parametrize("shape", SHAPES)
def test_scatter_matches_torch(shape):
    x = _x(shape)
    g = torch.Generator().manual_seed(2)
    idx = torch.randint(0, shape[-1], shape[:-1] + (2,), generator=g)
    src = torch.randn(*idx.shape, generator=g)
    got = _out(ScatterNode, {"tensor": x, "index": idx, "src": src}, dim=-1, reduce="add")
    assert torch.equal(got, torch.scatter_add(x, -1, idx, src))
    uniq = torch.arange(2).expand(*idx.shape).contiguous()
    got = _out(ScatterNode, {"tensor": x, "index": uniq, "src": src}, dim=-1)
    assert torch.equal(got, torch.scatter(x, -1, uniq, src))


def test_scatter_grad_input_unchanged_and_errors():
    x = torch.zeros(2, 3, requires_grad=True)
    src = torch.ones(2, 1, requires_grad=True)
    idx = torch.tensor([[1], [1]])
    out = _out(ScatterNode, {"tensor": x, "index": idx, "src": src}, dim=1, reduce="add")
    (out * 3).sum().backward()
    assert src.grad.eq(3).all() and x.grad.eq(3).all()
    assert x.detach().eq(0).all()
    with pytest.raises(ValueError, match="integer tensor"):
        _out(ScatterNode, {"tensor": x, "index": idx.bool(), "src": src}, dim=1)
    with pytest.raises(ValueError, match="reduce"):
        _out(ScatterNode, {"tensor": x, "index": idx, "src": src}, dim=1, reduce="mul")


# -- Transpose / Flip / Roll --------------------------------------------

@pytest.mark.parametrize("shape", SHAPES)
def test_transpose_flip_roll_match_torch(shape):
    x = _x(shape)
    assert torch.equal(_out(TransposeNode, {"tensor": x}, dim0=0, dim1=-1), x.transpose(0, -1))
    assert torch.equal(_out(TransposeNode, {"tensor": x}), x.transpose(-2, -1))
    assert torch.equal(_out(FlipNode, {"tensor": x}, dims="0,-1"), torch.flip(x, [0, -1]))
    assert torch.equal(_out(RollNode, {"tensor": x}, shifts="1,-2", dims="0,-1"), torch.roll(x, (1, -2), (0, -1)))
    assert torch.equal(_out(RollNode, {"tensor": x}, shifts="3", dims=""), torch.roll(x, 3))


def test_transpose_flip_roll_grad():
    for cls, params in ((TransposeNode, {}), (FlipNode, {"dims": "-1"}), (RollNode, {"shifts": "1"})):
        x = _x((3, 4), grad=True)
        w = torch.arange(12.0).reshape(_out(cls, {"tensor": x.detach()}, **params).shape)
        (_out(cls, {"tensor": x}, **params) * w).sum().backward()
        assert x.grad is not None and x.grad.abs().sum() > 0, cls


def test_transpose_flip_roll_errors():
    x = torch.zeros(2, 3)
    with pytest.raises(ValueError, match="dim1=2 is out of range"):
        _out(TransposeNode, {"tensor": x}, dim0=0, dim1=2)
    with pytest.raises(ValueError, match="integers"):
        _out(FlipNode, {"tensor": x}, dims="x")
    with pytest.raises(ValueError, match="twice"):
        _out(FlipNode, {"tensor": x}, dims="1,-1")
    with pytest.raises(ValueError, match="one shift per dim"):
        _out(RollNode, {"tensor": x}, shifts="1,2", dims="0")


# -- Expand / Repeat ----------------------------------------------------

@pytest.mark.parametrize("shape", [(3, 1), (2, 1, 4)])
def test_expand_matches_torch(shape):
    x = _x(shape)
    sizes = [-1] * len(shape)
    sizes[shape.index(1)] = 5
    assert torch.equal(_out(ExpandNode, {"tensor": x}, sizes=",".join(map(str, sizes))), x.expand(*sizes))
    lead = [2] + sizes
    assert torch.equal(_out(ExpandNode, {"tensor": x}, sizes=str(lead)), x.expand(*lead))


def test_expand_grad_and_non_singleton():
    x = _x((3, 1), grad=True)
    _out(ExpandNode, {"tensor": x}, sizes="3,4").sum().backward()
    assert x.grad.eq(4).all()
    with pytest.raises(ValueError, match="dim 0 has size 3, which is not 1"):
        _out(ExpandNode, {"tensor": x}, sizes="6,4")
    with pytest.raises(ValueError, match="at least one per dim"):
        _out(ExpandNode, {"tensor": x}, sizes="4")


@pytest.mark.parametrize("shape", SHAPES)
def test_repeat_matches_torch(shape):
    x = _x(shape)
    reps = [2] + [1] * (len(shape) - 1)
    assert torch.equal(_out(RepeatNode, {"tensor": x}, repeats=",".join(map(str, reps))), x.repeat(*reps))
    assert torch.equal(_out(RepeatNode, {"tensor": x}, repeats="2," + ",".join(["1"] * len(shape))), x.repeat(2, *[1] * len(shape)))
    assert _out(RepeatNode, {"tensor": x}, repeats=",".join(["0"] * len(shape))).numel() == 0


def test_repeat_grad_and_errors():
    x = _x((2, 3), grad=True)
    _out(RepeatNode, {"tensor": x}, repeats="2,2").sum().backward()
    assert x.grad.eq(4).all()
    with pytest.raises(ValueError, match="one per dim"):
        _out(RepeatNode, {"tensor": x}, repeats="2")
    with pytest.raises(ValueError, match="0 or more"):
        _out(RepeatNode, {"tensor": x}, repeats="-1,2")
