"""Conv3d and ConvTranspose1d: canvas node against torch, kept weights,
training, a checkpoint round trip, a Sequential and an exported script."""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from app.core.execution_context import ExecutionContext
from app.core.node_state_store import NodeStateStore
from app.nodes.cnn.conv3d_node import Conv3dNode
from app.nodes.cnn.conv_transpose1d_node import ConvTranspose1dNode
from app.nodes.utility.sequential_node import SequentialModelNode
from tests.test_export_contract import (
    _answer_line,
    _export,
    _grader_env,
    _node,
    _Run,
    _trigger,
    _wire,
)
from tests.test_export_run_parity import _engine_answer, _engine_run

CONV3D_CASES = [
    ((2, 1, 6, 7, 8), {"in_channels": 1, "out_channels": 4, "kernel_size": 3,
                       "stride": 1, "padding": 1}),
    ((3, 5, 9, 9), {"in_channels": 3, "out_channels": 2, "kernel_size": 2,
                    "stride": 2, "padding": 0}),
]
CONVT1D_CASES = [
    ((2, 4, 7), {"in_channels": 4, "out_channels": 3, "kernel_size": 2,
                 "stride": 2, "padding": 0, "output_padding": 0}),
    ((6, 5), {"in_channels": 6, "out_channels": 2, "kernel_size": 3,
              "stride": 3, "padding": 1, "output_padding": 2}),
]


def _ctx(node_id: str = "n1") -> ExecutionContext:
    return ExecutionContext(graph_id="g1", weights_persistent=True,
                            node_state_store=NodeStateStore(), current_node_id=node_id)


async def export_and_run(test_client, graph: dict, tmp_path: Path) -> dict:
    """Export *graph* the way the editor's button does and run the script
    like test_export_contract._run_like_a_grader (python -I, a grader's
    environment, --device cpu), except that THIS checkout's backend goes
    first on sys.path: a dev venv's editable install can point `app` at
    another checkout, which would not have the nodes under test. Returns
    the parsed answer line."""
    script = await _export(test_client, graph)
    folder = tmp_path / "grader"
    folder.mkdir()
    (folder / "exported_graph.py").write_bytes(script.encode("utf-8"))
    backend = str(Path(__file__).resolve().parents[1])
    launcher = (
        "import runpy, sys; sys.path.insert(0, sys.argv[1]); "
        "sys.argv = ['exported_graph.py', '--device', 'cpu']; "
        "runpy.run_path('exported_graph.py', run_name='__main__')"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", launcher, backend], cwd=folder,
        env=_grader_env(tmp_path / "home"), capture_output=True, check=False)
    run = _Run(done.returncode, done.stdout.decode("utf-8"),
               done.stderr.decode("utf-8", errors="replace"))
    assert run.returncode == 0, run.stderr
    return json.loads(_answer_line(run))


def _conv_out(size, k, s, p):
    return (size + 2 * p - k) // s + 1


def _convt_out(size, k, s, p, op):
    return (size - 1) * s - 2 * p + k + op


@pytest.mark.parametrize("shape,params", CONV3D_CASES)
def test_conv3d_matches_torch_and_the_shape_rule(shape, params):
    node, ctx = Conv3dNode(), _ctx()
    x = torch.randn(*shape)
    y = node.execute({"tensor": x}, params, context=ctx)["tensor"]
    module = node.get_or_build_module(ctx, params)
    assert isinstance(module, nn.Conv3d)
    reference = nn.Conv3d(**params)
    reference.load_state_dict(module.state_dict())
    assert torch.allclose(y, reference(x))
    k, s, p = params["kernel_size"], params["stride"], params["padding"]
    assert y.shape[-4:] == (params["out_channels"],
                            *(_conv_out(n, k, s, p) for n in shape[-3:]))
    c_in, c_out = params["in_channels"], params["out_channels"]
    assert sum(t.numel() for t in module.parameters()) == c_out * c_in * k ** 3 + c_out


@pytest.mark.parametrize("shape,params", CONVT1D_CASES)
def test_conv_transpose1d_matches_torch_and_the_shape_rule(shape, params):
    node, ctx = ConvTranspose1dNode(), _ctx()
    x = torch.randn(*shape)
    y = node.execute({"tensor": x}, params, context=ctx)["tensor"]
    module = node.get_or_build_module(ctx, params)
    reference = nn.ConvTranspose1d(**params)
    reference.load_state_dict(module.state_dict())
    assert torch.allclose(y, reference(x))
    assert y.shape[-2:] == (params["out_channels"], _convt_out(
        shape[-1], params["kernel_size"], params["stride"], params["padding"],
        params["output_padding"]))
    c_in, c_out, k = params["in_channels"], params["out_channels"], params["kernel_size"]
    assert sum(t.numel() for t in module.parameters()) == c_in * c_out * k + c_out


@pytest.mark.parametrize("node_cls,shape,params", [
    (Conv3dNode, *CONV3D_CASES[0]), (ConvTranspose1dNode, *CONVT1D_CASES[0]),
])
def test_trains_and_survives_a_checkpoint(node_cls, shape, params, tmp_path):
    node, ctx = node_cls(), _ctx()
    x = torch.randn(*shape)
    module = node.get_or_build_module(ctx, params)
    before = module.weight.detach().clone()
    opt = torch.optim.SGD(module.parameters(), lr=0.1)
    node.execute({"tensor": x}, params, context=ctx)["tensor"].pow(2).mean().backward()
    opt.step()
    assert not torch.equal(before, module.weight)
    # The kept module is the one the next run uses.
    assert node.get_or_build_module(ctx, params) is module
    trained = node.execute({"tensor": x}, params, context=ctx)["tensor"]

    path = tmp_path / "layer.pt"
    torch.save(module.state_dict(), path)
    fresh_node, fresh_ctx = node_cls(), _ctx()
    fresh = fresh_node.get_or_build_module(fresh_ctx, params)
    fresh.load_state_dict(torch.load(path, weights_only=True))
    assert torch.equal(fresh_node.execute({"tensor": x}, params, context=fresh_ctx)["tensor"],
                       trained)


def test_errors_name_the_param():
    with pytest.raises(ValueError, match="Conv3d: out_channels must be at least 1"):
        Conv3dNode().execute({"tensor": torch.randn(1, 1, 4, 4, 4)}, {"out_channels": 0})
    with pytest.raises(ValueError, match=r"Conv3d: the input must be \(C, D, H, W\)"):
        Conv3dNode().execute({"tensor": torch.randn(1, 4, 4)}, {})
    with pytest.raises(ValueError, match="ConvTranspose1d: output_padding must be smaller than stride"):
        ConvTranspose1dNode().execute({"tensor": torch.randn(1, 64, 5)}, {"output_padding": 2})
    with pytest.raises(ValueError, match=r"ConvTranspose1d: the input must be \(C, L\)"):
        ConvTranspose1dNode().execute({"tensor": torch.randn(64)}, {})


def test_metadata_and_keywords():
    for cls in (Conv3dNode, ConvTranspose1dNode):
        assert cls.CATEGORY == "CNN"
        assert f"nn.{cls.NODE_NAME}" in cls.KEYWORDS


def _single(kind, params):
    return {
        "version": 2,
        "nodes": [
            {"id": "in", "type": "Input", "ports": [{"id": "p_x", "name": "x"}]},
            {"id": "l", "type": kind, "params": params},
            {"id": "out", "type": "Output", "ports": [{"id": "p_y", "name": "y"}]},
        ],
        "edges": [
            {"id": "e1", "source": "in", "sourceHandle": "p_x", "target": "l"},
            {"id": "e2", "source": "l", "target": "out", "targetHandle": "p_y"},
        ],
    }


@pytest.mark.parametrize("kind,torch_cls,params,shape", [
    ("Conv3d", nn.Conv3d, CONV3D_CASES[0][1], (2, 1, 6, 7, 8)),
    ("ConvTranspose1d", nn.ConvTranspose1d, CONVT1D_CASES[1][1], (1, 6, 5)),
])
def test_in_a_sequential(kind, torch_cls, params, shape):
    spec = _single(kind, params)
    model = SequentialModelNode().execute({}, {"layers": json.dumps(spec)})["model"]
    layer = next(m for m in model.modules() if isinstance(m, torch_cls))
    x = torch.randn(*shape)
    assert torch.allclose(model(x), layer(x))
    # Its weights are in the model's state dict, so a checkpoint keeps them.
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    again = SequentialModelNode().execute({}, {"layers": json.dumps(spec)})["model"]
    again.load_state_dict(torch.load(buffer, weights_only=True))
    assert torch.equal(again(x), model(x))


@pytest.mark.asyncio
async def test_exported_script_gives_the_engine_output(test_client, tmp_path: Path):
    graph = {
        "name": "convs",
        "settings": {"seed": 0},
        "nodes": [
            _node("start", "Start", {}),
            _node("vol", "TensorCreate", {"shape": "1,2,4,5,6", "fill": "randn",
                                          "value": 0.0, "requires_grad": False}),
            _node("seq", "TensorCreate", {"shape": "2,3,7", "fill": "randn",
                                          "value": 0.0, "requires_grad": False}),
            _node("c3", "Conv3d", {"in_channels": 2, "out_channels": 3,
                                   "kernel_size": 3, "stride": 2, "padding": 1}),
            _node("t1", "ConvTranspose1d", {"in_channels": 3, "out_channels": 2,
                                            "kernel_size": 3, "stride": 2,
                                            "padding": 0, "output_padding": 1}),
            _node("o-c3", "GraphOutput", {"name": "c3", "description": ""}),
            _node("o-t1", "GraphOutput", {"name": "t1", "description": ""}),
        ],
        "edges": [
            _trigger("start", "vol"),
            _trigger("start", "seq"),
            _wire("vol", "tensor", "c3", "tensor"),
            _wire("seq", "tensor", "t1", "tensor"),
            _wire("c3", "tensor", "o-c3", "value"),
            _wire("t1", "tensor", "o-t1", "value"),
        ],
    }
    answer = await export_and_run(test_client, graph, tmp_path)
    assert answer["c3"]["shape"] == [1, 3, 2, 3, 3]
    assert answer["t1"]["shape"] == [2, 2, _convt_out(7, 3, 2, 0, 1)]

    results, _ = await asyncio.to_thread(_engine_run, graph, 0)
    assert answer == _engine_answer(graph, results)
