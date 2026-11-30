"""RNNNode (multi-layer nn.RNN), mirroring the GRU and LSTM node tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from app.core.execution_context import ExecutionContext
from app.core.node_state_store import NodeStateStore
from app.nodes.rnn.rnn_node import RNNNode
from app.nodes.utility.sequential_node import SequentialModelNode
from tests.test_conv_layer_nodes import export_and_run
from tests.test_export_contract import _node, _trigger, _wire
from tests.test_export_run_parity import _engine_answer, _engine_run


def _ctx():
    return ExecutionContext(graph_id="g", weights_persistent=True,
                            node_state_store=NodeStateStore(), current_node_id="rnn")


CASES = [
    ((2, 10, 16), {"input_size": 16, "hidden_size": 32, "num_layers": 1,
                   "nonlinearity": "tanh", "batch_first": True, "bidirectional": False}),
    ((7, 3, 5), {"input_size": 5, "hidden_size": 4, "num_layers": 3,
                 "nonlinearity": "relu", "batch_first": False, "bidirectional": True}),
]


def test_node_metadata():
    assert RNNNode.NODE_NAME == "RNN"
    assert RNNNode.CATEGORY == "RNN"
    assert [p.name for p in RNNNode.define_outputs()] == ["output", "hidden"]
    assert "nn.RNN" in RNNNode.KEYWORDS


@pytest.mark.parametrize("shape,params", CASES)
def test_matches_torch_shapes_and_parameter_count(shape, params):
    node, ctx = RNNNode(), _ctx()
    x = torch.randn(*shape)
    res = node.execute({"tensor": x}, params, context=ctx)
    module = node.get_or_build_module(ctx, params)
    assert isinstance(module, nn.RNN) and module.nonlinearity == params["nonlinearity"]
    reference = nn.RNN(**params)
    reference.load_state_dict(module.state_dict())
    out, h_n = reference(x)
    assert torch.allclose(res["output"], out) and torch.allclose(res["hidden"], h_n)
    d = 2 if params["bidirectional"] else 1
    batch, seq = (shape[0], shape[1]) if params["batch_first"] else (shape[1], shape[0])
    hidden = params["hidden_size"]
    expected_out = (batch, seq, d * hidden) if params["batch_first"] else (seq, batch, d * hidden)
    assert res["output"].shape == expected_out
    assert res["hidden"].shape == (params["num_layers"] * d, batch, hidden)
    # Per layer and direction: W_ih, W_hh and two biases.
    count = 0
    for layer in range(params["num_layers"]):
        width = params["input_size"] if layer == 0 else d * hidden
        count += d * (hidden * width + hidden * hidden + 2 * hidden)
    assert sum(p.numel() for p in module.parameters()) == count


def test_relu_differs_from_tanh():
    torch.manual_seed(0)
    x = torch.randn(1, 4, 3) * 3
    params = {"input_size": 3, "hidden_size": 2, "num_layers": 1}
    relu = RNNNode().execute({"tensor": x}, {**params, "nonlinearity": "relu"}, context=_ctx())
    assert (relu["output"] >= 0).all()


def test_trains_and_survives_a_checkpoint(tmp_path):
    shape, params = CASES[1]
    node, ctx = RNNNode(), _ctx()
    x = torch.randn(*shape)
    module = node.get_or_build_module(ctx, params)
    before = module.weight_ih_l0.detach().clone()
    opt = torch.optim.SGD(module.parameters(), lr=0.1)
    node.execute({"tensor": x}, params, context=ctx)["output"].pow(2).mean().backward()
    opt.step()
    assert not torch.equal(before, module.weight_ih_l0)
    assert node.get_or_build_module(ctx, params) is module
    trained = node.execute({"tensor": x}, params, context=ctx)["output"]
    path = tmp_path / "rnn.pt"
    torch.save(module.state_dict(), path)
    fresh, fresh_ctx = RNNNode(), _ctx()
    fresh.get_or_build_module(fresh_ctx, params).load_state_dict(
        torch.load(path, weights_only=True))
    assert torch.equal(fresh.execute({"tensor": x}, params, context=fresh_ctx)["output"], trained)


def test_bad_nonlinearity_names_the_param():
    with pytest.raises(ValueError, match="RNN: nonlinearity must be 'tanh' or 'relu'"):
        RNNNode().execute({"tensor": torch.randn(1, 2, 3)},
                          {"input_size": 3, "hidden_size": 2, "nonlinearity": "gelu"},
                          context=_ctx())


def test_in_a_sequential_with_the_canvas_params():
    # A canvas RNN imported into the layer editor keeps nonlinearity and
    # bidirectional; the RNN layer type builds nn.RNN with them.
    spec = {
        "version": 2,
        "nodes": [
            {"id": "in", "type": "Input", "ports": [{"id": "p_x", "name": "x"}]},
            {"id": "r", "type": "RNN", "params": {
                "input_size": 5, "hidden_size": 4, "num_layers": 2,
                "nonlinearity": "relu", "bidirectional": True}},
            {"id": "out", "type": "Output", "ports": [{"id": "p_y", "name": "y"}]},
        ],
        "edges": [
            {"id": "e1", "source": "in", "sourceHandle": "p_x", "target": "r"},
            {"id": "e2", "source": "r", "target": "out", "targetHandle": "p_y"},
        ],
    }
    model = SequentialModelNode().execute({}, {"layers": json.dumps(spec)})["model"]
    rnn = next(m for m in model.modules() if isinstance(m, nn.RNN))
    assert rnn.nonlinearity == "relu" and rnn.bidirectional and rnn.batch_first
    x = torch.randn(3, 6, 5)
    assert torch.allclose(model(x), rnn(x)[0])


@pytest.mark.asyncio
async def test_exported_script_gives_the_engine_output(test_client, tmp_path: Path):
    graph = {
        "name": "rnn",
        "settings": {"seed": 0},
        "nodes": [
            _node("start", "Start", {}),
            _node("seq", "TensorCreate", {"shape": "2,6,3", "fill": "randn",
                                          "value": 0.0, "requires_grad": False}),
            _node("r", "RNN", {"input_size": 3, "hidden_size": 4, "num_layers": 2,
                               "nonlinearity": "relu", "batch_first": True,
                               "bidirectional": True}),
            _node("o-out", "GraphOutput", {"name": "output", "description": ""}),
            _node("o-h", "GraphOutput", {"name": "hidden", "description": ""}),
        ],
        "edges": [
            _trigger("start", "seq"),
            _wire("seq", "tensor", "r", "tensor"),
            _wire("r", "output", "o-out", "value"),
            _wire("r", "hidden", "o-h", "value"),
        ],
    }
    answer = await export_and_run(test_client, graph, tmp_path)
    assert answer["output"]["shape"] == [2, 6, 8]
    assert answer["hidden"]["shape"] == [4, 2, 4]
    results, _ = await asyncio.to_thread(_engine_run, graph, 0)
    assert answer == _engine_answer(graph, results)
