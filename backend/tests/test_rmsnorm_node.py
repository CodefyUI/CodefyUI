"""RMSNormNode: nn.RMSNorm, or RMSNormFallback on a torch without it."""

from __future__ import annotations

import asyncio
import json
import pickle
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from app.core.execution_context import ExecutionContext
from app.core.node_state_store import NodeStateStore
from app.nodes.normalization.rmsnorm_node import RMSNormNode
from app.nodes.utility.sequential_modules import RMSNormFallback
from app.nodes.utility.sequential_node import SequentialModelNode
from tests.test_conv_layer_nodes import export_and_run
from tests.test_export_contract import _node, _trigger, _wire
from tests.test_export_run_parity import _engine_answer, _engine_run
from tests.test_pooling_layer_nodes import _chain

CASES = [((2, 5, 8), "8", [8]), ((3, 4, 6), "4,6", [4, 6])]


def _ctx():
    return ExecutionContext(graph_id="g", weights_persistent=True,
                            node_state_store=NodeStateStore(), current_node_id="rms")


def _by_hand(x, dims, eps, weight):
    axes = tuple(range(-len(dims), 0))
    return x * torch.rsqrt(x.pow(2).mean(dim=axes, keepdim=True) + eps) * weight


@pytest.fixture(params=["native", "fallback"])
def torch_path(request, monkeypatch):
    if request.param == "fallback":
        monkeypatch.delattr(nn, "RMSNorm", raising=False)
    elif not hasattr(nn, "RMSNorm"):
        pytest.skip("this torch has no nn.RMSNorm")
    return request.param


@pytest.mark.parametrize("shape,raw,dims", CASES)
def test_matches_the_formula_on_both_paths(torch_path, shape, raw, dims):
    node, ctx = RMSNormNode(), _ctx()
    x = torch.randn(*shape, requires_grad=True)
    y = node.execute({"tensor": x}, {"normalized_shape": raw, "eps": 1e-6}, context=ctx)["tensor"]
    module = node.get_or_build_module(ctx, {"normalized_shape": raw, "eps": 1e-6})
    assert isinstance(module, RMSNormFallback) == (torch_path == "fallback")
    assert torch.allclose(y, _by_hand(x, dims, 1e-6, module.weight), atol=1e-6)
    assert y.shape == x.shape
    assert sum(p.numel() for p in module.parameters()) == torch.Size(dims).numel()
    y.sum().backward()
    assert x.grad is not None


def test_fallback_equals_native_and_shares_its_state_dict():
    if not hasattr(nn, "RMSNorm"):
        pytest.skip("this torch has no nn.RMSNorm")
    native, fallback = nn.RMSNorm([4, 6]), RMSNormFallback([4, 6])
    with torch.no_grad():
        native.weight.uniform_(0.5, 1.5)
    fallback.load_state_dict(native.state_dict())
    x = torch.randn(3, 4, 6)
    assert torch.allclose(native(x), fallback(x), atol=1e-6)
    # eps=None means the dtype's machine epsilon in both.
    assert torch.allclose(nn.RMSNorm(6)(x), RMSNormFallback(6)(x), atol=1e-6)
    assert isinstance(pickle.loads(pickle.dumps(fallback)), RMSNormFallback)


def test_trains_and_survives_a_checkpoint(torch_path, tmp_path):
    params = {"normalized_shape": "8", "eps": 1e-6}
    node, ctx = RMSNormNode(), _ctx()
    x = torch.randn(2, 5, 8)
    module = node.get_or_build_module(ctx, params)
    before = module.weight.detach().clone()
    opt = torch.optim.SGD(module.parameters(), lr=0.1)
    (node.execute({"tensor": x}, params, context=ctx)["tensor"] * torch.arange(8.0)).sum().backward()
    opt.step()
    assert not torch.equal(before, module.weight)
    trained = node.execute({"tensor": x}, params, context=ctx)["tensor"]
    torch.save(module.state_dict(), tmp_path / "rms.pt")
    fresh, fresh_ctx = RMSNormNode(), _ctx()
    fresh.get_or_build_module(fresh_ctx, params).load_state_dict(
        torch.load(tmp_path / "rms.pt", weights_only=True))
    assert torch.equal(fresh.execute({"tensor": x}, params, context=fresh_ctx)["tensor"], trained)


def test_errors_name_the_param():
    with pytest.raises(ValueError, match="RMSNorm: normalized_shape must be positive"):
        RMSNormNode().execute({"tensor": torch.randn(2, 8)}, {"normalized_shape": "0"})
    with pytest.raises(ValueError, match=r"RMSNorm: normalized_shape \[6\] must match"):
        RMSNormNode().execute({"tensor": torch.randn(2, 8)}, {"normalized_shape": "6"})
    assert "nn.RMSNorm" in RMSNormNode.KEYWORDS


def test_in_a_sequential(torch_path):
    spec = _chain(("Linear", {"in_features": 4, "out_features": 6}),
                  ("RMSNorm", {"normalized_shape": 6}))
    model = SequentialModelNode().execute({}, {"layers": json.dumps(spec)})["model"]
    linear = next(m for m in model.modules() if isinstance(m, nn.Linear))
    norm = [m for m in model.modules() if type(m).__name__ in ("RMSNorm", "RMSNormFallback")]
    assert len(norm) == 1
    assert isinstance(norm[0], RMSNormFallback) == (torch_path == "fallback")
    x = torch.randn(3, 4)
    assert torch.allclose(model(x), norm[0](linear(x)))


@pytest.mark.asyncio
async def test_exported_script_gives_the_engine_output(test_client, tmp_path: Path):
    graph = {
        "name": "rmsnorm",
        "settings": {"seed": 0},
        "nodes": [
            _node("start", "Start", {}),
            _node("x", "TensorCreate", {"shape": "2,3,8", "fill": "randn",
                                        "value": 0.0, "requires_grad": False}),
            _node("n", "RMSNorm", {"normalized_shape": "8", "eps": 1e-6}),
            _node("o-x", "GraphOutput", {"name": "x", "description": ""}),
            _node("o-n", "GraphOutput", {"name": "normed", "description": ""}),
        ],
        "edges": [
            _trigger("start", "x"),
            _wire("x", "tensor", "n", "tensor"),
            _wire("x", "tensor", "o-x", "value"),
            _wire("n", "tensor", "o-n", "value"),
        ],
    }
    answer = await export_and_run(test_client, graph, tmp_path)
    x = torch.tensor(answer["x"]["values"])
    assert torch.allclose(torch.tensor(answer["normed"]["values"]),
                          _by_hand(x, [8], 1e-6, torch.ones(8)), atol=1e-5)
    results, _ = await asyncio.to_thread(_engine_run, graph, 0)
    assert answer == _engine_answer(graph, results)
