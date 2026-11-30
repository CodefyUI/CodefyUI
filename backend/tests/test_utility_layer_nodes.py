"""Identity, PixelShuffle and Dropout2d: canvas node against torch, inside a
SequentialModel and in an exported script."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from app.nodes.cnn.dropout2d_node import Dropout2dNode
from app.nodes.cnn.pixel_shuffle_node import PixelShuffleNode
from app.nodes.utility.identity_node import IdentityNode
from app.nodes.utility.sequential_node import SequentialModelNode
from tests.test_conv_layer_nodes import export_and_run
from tests.test_export_contract import _node, _trigger, _wire
from tests.test_export_run_parity import _engine_answer, _engine_run
from tests.test_pooling_layer_nodes import _chain


@pytest.mark.parametrize("shape", [(2, 3), (1, 4, 5, 6)])
def test_identity_returns_its_input(shape):
    x = torch.randn(*shape, requires_grad=True)
    y = IdentityNode().execute({"tensor": x}, {})["tensor"]
    assert torch.equal(y, x)
    y.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


@pytest.mark.parametrize("shape,r", [((2, 12, 3, 4), 2), ((18, 2, 5), 3)])
def test_pixel_shuffle_matches_torch(shape, r):
    torch.manual_seed(0)
    x = torch.randn(*shape, requires_grad=True)
    y = PixelShuffleNode().execute({"tensor": x}, {"upscale_factor": r})["tensor"]
    assert torch.equal(y, nn.PixelShuffle(r)(x))
    *lead, c, h, w = shape
    assert y.shape == (*lead, c // (r * r), h * r, w * r)
    y.pow(2).sum().backward()
    assert x.grad.abs().sum() > 0


def test_pixel_shuffle_errors_name_the_param():
    with pytest.raises(ValueError, match=r"PixelShuffle: the channel count \(6\) must be divisible by upscale_factor squared \(4\)"):
        PixelShuffleNode().execute({"tensor": torch.randn(1, 6, 2, 2)}, {"upscale_factor": 2})
    with pytest.raises(ValueError, match="PixelShuffle: upscale_factor must be at least 1"):
        PixelShuffleNode().execute({"tensor": torch.randn(1, 4, 2, 2)}, {"upscale_factor": 0})


@pytest.mark.parametrize("shape", [(4, 16, 3, 3), (32, 2, 2)])
def test_dropout2d_drops_whole_channels(shape):
    torch.manual_seed(0)
    x = torch.ones(*shape, requires_grad=True)
    y = Dropout2dNode().execute({"tensor": x}, {"p": 0.5})["tensor"]
    torch.manual_seed(0)
    batched = x if x.dim() == 4 else x.unsqueeze(0)
    assert torch.equal(y, nn.Dropout2d(0.5).train()(batched).reshape(shape))
    flat = y.reshape(-1, shape[-2] * shape[-1])
    # Each channel is all zeros or all 2.0 (scaled by 1/(1-p)).
    assert all(set(row.tolist()) in ({0.0}, {2.0}) for row in flat)
    assert {0.0, 2.0} <= set(flat[:, 0].tolist())
    y.sum().backward()
    assert x.grad.abs().sum() > 0


def test_dropout2d_errors():
    with pytest.raises(ValueError, match="Dropout2d: p must be at most 1"):
        Dropout2dNode().execute({"tensor": torch.randn(1, 2, 3, 3)}, {"p": 1.5})
    with pytest.raises(ValueError, match=r"Dropout2d: the input must be \(C, H, W\)"):
        Dropout2dNode().execute({"tensor": torch.randn(1, 2, 3)[0]}, {})


def test_metadata_and_keywords():
    for cls in (IdentityNode, PixelShuffleNode, Dropout2dNode):
        assert f"nn.{cls.NODE_NAME}" in cls.KEYWORDS
    assert IdentityNode.CATEGORY == "Utility"
    assert PixelShuffleNode.CATEGORY == Dropout2dNode.CATEGORY == "CNN"


def test_in_a_sequential_trains_through_them():
    spec = _chain(
        ("Conv2d", {"in_channels": 1, "out_channels": 8, "kernel_size": 3,
                    "stride": 1, "padding": 1}),
        ("Dropout2d", {"p": 0.25}),
        ("Identity", {}),
        ("PixelShuffle", {"upscale_factor": 2}),
    )
    model = SequentialModelNode().execute({}, {"layers": json.dumps(spec)})["model"]
    conv = next(m for m in model.modules() if isinstance(m, nn.Conv2d))
    x = torch.randn(2, 1, 5, 4)
    model.eval()  # Dropout2d is a no-op in eval
    y = model(x)
    assert y.shape == (2, 2, 10, 8)
    assert torch.allclose(y, nn.PixelShuffle(2)(conv(x)))
    assert sum(p.numel() for p in model.parameters()) == 8 * 9 + 8
    model.train()
    before = conv.weight.detach().clone()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    model(x).pow(2).mean().backward()
    opt.step()
    assert not torch.equal(before, conv.weight)


@pytest.mark.asyncio
async def test_exported_script_gives_the_engine_output(test_client, tmp_path: Path):
    graph = {
        "name": "utility-layers",
        "settings": {"seed": 0},
        "nodes": [
            _node("start", "Start", {}),
            _node("img", "TensorCreate", {"shape": "2,8,3,3", "fill": "randn",
                                          "value": 0.0, "requires_grad": False}),
            _node("id", "Identity", {}),
            _node("ps", "PixelShuffle", {"upscale_factor": 2}),
            _node("d2", "Dropout2d", {"p": 0.5}),
            _node("o-id", "GraphOutput", {"name": "identity", "description": ""}),
            _node("o-ps", "GraphOutput", {"name": "shuffled", "description": ""}),
            _node("o-d2", "GraphOutput", {"name": "dropped", "description": ""}),
        ],
        "edges": [
            _trigger("start", "img"),
            _wire("img", "tensor", "id", "tensor"),
            _wire("id", "tensor", "ps", "tensor"),
            _wire("img", "tensor", "d2", "tensor"),
            _wire("id", "tensor", "o-id", "value"),
            _wire("ps", "tensor", "o-ps", "value"),
            _wire("d2", "tensor", "o-d2", "value"),
        ],
    }
    answer = await export_and_run(test_client, graph, tmp_path)
    assert answer["shuffled"]["shape"] == [2, 2, 6, 6]
    shuffled = torch.tensor(answer["shuffled"]["values"])
    assert torch.allclose(shuffled, nn.PixelShuffle(2)(torch.tensor(answer["identity"]["values"])))
    results, _ = await asyncio.to_thread(_engine_run, graph, 0)
    assert answer == _engine_answer(graph, results)
