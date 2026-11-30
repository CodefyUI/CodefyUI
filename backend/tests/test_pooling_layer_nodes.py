"""MaxPool1d, AvgPool1d, AdaptiveAvgPool1d and AdaptiveMaxPool2d: canvas
node, Sequential layer and exported script all agree with torch."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from app.nodes.cnn.adaptive_avgpool1d_node import AdaptiveAvgPool1dNode
from app.nodes.cnn.adaptive_maxpool2d_node import AdaptiveMaxPool2dNode
from app.nodes.cnn.avgpool1d_node import AvgPool1dNode
from app.nodes.cnn.maxpool1d_node import MaxPool1dNode
from app.nodes.cnn.maxpool3d_node import MaxPool3dNode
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


def _out_len(length, kernel, stride, padding):
    return (length + 2 * padding - kernel) // stride + 1


# ── Canvas nodes against the direct torch call ──────────────────────────


@pytest.mark.parametrize("node_cls,torch_cls", [
    (MaxPool1dNode, nn.MaxPool1d), (AvgPool1dNode, nn.AvgPool1d),
])
@pytest.mark.parametrize("shape,params", [
    ((2, 3, 16), {"kernel_size": 2, "stride": 2, "padding": 0}),
    ((4, 7), {"kernel_size": 3, "stride": 1, "padding": 1}),
])
def test_pool1d_matches_torch(node_cls, torch_cls, shape, params):
    torch.manual_seed(0)
    x = torch.randn(*shape)
    got = node_cls().execute({"tensor": x}, dict(params))["tensor"]
    want = torch_cls(**params)(x)
    assert torch.equal(got, want)
    assert got.shape[-1] == _out_len(shape[-1], params["kernel_size"],
                                     params["stride"], params["padding"])


@pytest.mark.parametrize("node_cls", [MaxPool1dNode, AvgPool1dNode])
def test_pool1d_blank_stride_is_kernel_size(node_cls):
    x = torch.randn(1, 2, 12)
    got = node_cls().execute({"tensor": x}, {"kernel_size": 3, "stride": ""})["tensor"]
    assert got.shape == (1, 2, 4)


@pytest.mark.parametrize("node_cls,name", [
    (MaxPool1dNode, "MaxPool1d"), (AvgPool1dNode, "AvgPool1d"),
])
def test_pool1d_errors_name_the_param(node_cls, name):
    with pytest.raises(ValueError, match=rf"{name}: kernel_size must be at least 1"):
        node_cls().execute({"tensor": torch.randn(1, 2, 8)}, {"kernel_size": 0})
    with pytest.raises(ValueError, match=rf"{name}: padding must be at most half"):
        node_cls().execute({"tensor": torch.randn(1, 2, 8)}, {"kernel_size": 2, "padding": 2})
    with pytest.raises(ValueError, match=rf"{name}: the input must be \(C, L\).*Unsqueeze"):
        node_cls().execute({"tensor": torch.randn(8)}, {})


@pytest.mark.parametrize("shape,size", [((2, 3, 17), 1), ((3, 10), 4)])
def test_adaptive_avgpool1d_matches_torch(shape, size):
    torch.manual_seed(1)
    x = torch.randn(*shape)
    got = AdaptiveAvgPool1dNode().execute({"tensor": x}, {"output_size": size})["tensor"]
    assert torch.equal(got, nn.AdaptiveAvgPool1d(size)(x))
    assert got.shape == (*shape[:-1], size)


def test_adaptive_avgpool1d_errors():
    with pytest.raises(ValueError, match="AdaptiveAvgPool1d: output_size must be at least 1"):
        AdaptiveAvgPool1dNode().execute({"tensor": torch.randn(1, 2, 8)}, {"output_size": 0})
    with pytest.raises(ValueError, match=r"AdaptiveAvgPool1d: the input must be \(C, L\)"):
        AdaptiveAvgPool1dNode().execute({"tensor": torch.randn(1, 2, 3, 4)}, {})


@pytest.mark.parametrize("shape,hw", [((2, 3, 9, 7), (1, 1)), ((3, 8, 8), (2, 3))])
def test_adaptive_maxpool2d_matches_torch(shape, hw):
    torch.manual_seed(2)
    x = torch.randn(*shape)
    got = AdaptiveMaxPool2dNode().execute(
        {"tensor": x}, {"output_height": hw[0], "output_width": hw[1]})["tensor"]
    assert torch.equal(got, nn.AdaptiveMaxPool2d(hw)(x))
    assert got.shape == (*shape[:-2], *hw)


def test_adaptive_maxpool2d_errors():
    with pytest.raises(ValueError, match="AdaptiveMaxPool2d: output_width must be at least 1"):
        AdaptiveMaxPool2dNode().execute({"tensor": torch.randn(1, 2, 8, 8)}, {"output_width": 0})
    with pytest.raises(ValueError, match=r"AdaptiveMaxPool2d: the input must be \(C, H, W\)"):
        AdaptiveMaxPool2dNode().execute({"tensor": torch.randn(8, 8)}, {})


@pytest.mark.parametrize("node_cls,params,shape", [
    (MaxPool1dNode, {}, (2, 3, 8)),
    (AvgPool1dNode, {"kernel_size": 3, "stride": 1, "padding": 1}, (2, 3, 8)),
    (AdaptiveAvgPool1dNode, {"output_size": 2}, (2, 3, 8)),
    (AdaptiveMaxPool2dNode, {"output_height": 2, "output_width": 2}, (2, 3, 6, 6)),
])
def test_gradients_flow(node_cls, params, shape):
    x = torch.randn(*shape, requires_grad=True)
    node_cls().execute({"tensor": x}, params)["tensor"].sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


@pytest.mark.parametrize("node_cls", [
    MaxPool1dNode, AvgPool1dNode, AdaptiveAvgPool1dNode, AdaptiveMaxPool2dNode,
    MaxPool3dNode,
])
def test_metadata_and_keywords(node_cls):
    assert node_cls.CATEGORY == "CNN"
    assert f"nn.{node_cls.NODE_NAME}" in node_cls.KEYWORDS


@pytest.mark.parametrize("shape,params", [
    ((2, 3, 8, 6, 4), {"kernel_size": 2, "stride": 2, "padding": 0}),
    ((3, 5, 7, 9), {"kernel_size": 3, "stride": 2, "padding": 1}),
])
def test_maxpool3d_matches_torch(shape, params):
    torch.manual_seed(3)
    x = torch.randn(*shape, requires_grad=True)
    got = MaxPool3dNode().execute({"tensor": x}, dict(params))["tensor"]
    assert torch.equal(got, nn.MaxPool3d(**params)(x))
    k, s, p = params["kernel_size"], params["stride"], params["padding"]
    assert got.shape[-3:] == tuple(_out_len(n, k, s, p) for n in shape[-3:])
    got.sum().backward()
    assert x.grad.abs().sum() > 0


def test_maxpool3d_errors():
    with pytest.raises(ValueError, match="MaxPool3d: stride must be at least 1"):
        MaxPool3dNode().execute({"tensor": torch.randn(1, 1, 4, 4, 4)}, {"stride": 0})
    with pytest.raises(ValueError, match=r"MaxPool3d: the input must be \(C, D, H, W\)"):
        MaxPool3dNode().execute({"tensor": torch.randn(1, 4, 4)}, {})


def test_maxpool3d_in_a_sequential_after_conv3d():
    spec = _chain(
        ("Conv3d", {"in_channels": 1, "out_channels": 2, "kernel_size": 3,
                    "stride": 1, "padding": 1}),
        ("MaxPool3d", {"kernel_size": 2, "stride": 2, "padding": 0}),
    )
    model = SequentialModelNode().execute({}, {"layers": json.dumps(spec)})["model"]
    x = torch.randn(2, 1, 4, 6, 8)
    conv = next(m for m in model.modules() if isinstance(m, nn.Conv3d))
    assert torch.allclose(model(x), nn.MaxPool3d(2, 2)(conv(x)))


# ── Inside a SequentialModel ─────────────────────────────────────────────


def _chain(*layers):
    nodes = [{"id": "in", "type": "Input", "ports": [{"id": "p_x", "name": "x"}]}]
    edges = []
    prev = "in"
    for i, (kind, params) in enumerate(layers):
        nid = f"l{i}"
        nodes.append({"id": nid, "type": kind, "params": params})
        edge = {"id": f"e{i}", "source": prev, "target": nid}
        if prev == "in":
            edge["sourceHandle"] = "p_x"
        edges.append(edge)
        prev = nid
    nodes.append({"id": "out", "type": "Output", "ports": [{"id": "p_y", "name": "y"}]})
    edges.append({"id": "e_out", "source": prev, "target": "out", "targetHandle": "p_y"})
    return {"version": 2, "nodes": nodes, "edges": edges}


def test_1d_pools_in_a_sequential_train_and_match_torch():
    spec = _chain(
        ("Conv1d", {"in_channels": 2, "out_channels": 4, "kernel_size": 3,
                    "stride": 1, "padding": 1}),
        ("MaxPool1d", {"kernel_size": 2, "stride": 2, "padding": 0}),
        ("AvgPool1d", {"kernel_size": 2, "stride": 2, "padding": 0}),
        ("AdaptiveAvgPool1d", {"output_size": 1}),
        ("Flatten", {}),
        ("Linear", {"in_features": 4, "out_features": 3}),
    )
    torch.manual_seed(0)
    model = SequentialModelNode().execute({}, {"layers": json.dumps(spec)})["model"]
    x = torch.randn(5, 2, 16)
    # The same stack built by hand with the model's own weights.
    conv, linear = [m for m in model.modules() if isinstance(m, (nn.Conv1d, nn.Linear))]
    pools = [m for m in model.modules()
             if isinstance(m, (nn.MaxPool1d, nn.AvgPool1d, nn.AdaptiveAvgPool1d))]
    assert [type(m) for m in pools] == [nn.MaxPool1d, nn.AvgPool1d, nn.AdaptiveAvgPool1d]
    want = linear(torch.flatten(nn.AdaptiveAvgPool1d(1)(
        nn.AvgPool1d(2, 2)(nn.MaxPool1d(2, 2)(conv(x)))), 1))
    y = model(x)
    assert y.shape == (5, 3)
    assert torch.allclose(y, want)
    # Pools add no parameters: only the conv and the linear are counted.
    assert sum(p.numel() for p in model.parameters()) == (2 * 4 * 3 + 4) + (4 * 3 + 3)
    # One optimizer step moves the conv weights through the pools.
    before = conv.weight.detach().clone()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    nn.functional.cross_entropy(model(x), torch.tensor([0, 1, 2, 0, 1])).backward()
    opt.step()
    assert not torch.equal(before, conv.weight)


def test_adaptive_maxpool2d_in_a_sequential():
    spec = _chain(
        ("Conv2d", {"in_channels": 1, "out_channels": 2, "kernel_size": 3,
                    "stride": 1, "padding": 1}),
        ("AdaptiveMaxPool2d", {"output_size": [2, 3]}),
    )
    model = SequentialModelNode().execute({}, {"layers": json.dumps(spec)})["model"]
    x = torch.randn(2, 1, 9, 7)
    conv = next(m for m in model.modules() if isinstance(m, nn.Conv2d))
    assert torch.allclose(model(x), nn.AdaptiveMaxPool2d((2, 3))(conv(x)))


# ── Exported script ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_exported_script_gives_the_same_output(test_client, tmp_path: Path):
    graph = {
        "name": "pools",
        "settings": {"seed": 0},
        "nodes": [
            _node("start", "Start", {}),
            _node("seq", "TensorCreate", {"shape": "2,3,12", "fill": "randn",
                                          "value": 0.0, "requires_grad": False}),
            _node("img", "TensorCreate", {"shape": "1,2,7,5", "fill": "randn",
                                          "value": 0.0, "requires_grad": False}),
            _node("mp", "MaxPool1d", {"kernel_size": 3, "stride": 2, "padding": 1}),
            _node("ap", "AvgPool1d", {"kernel_size": 2, "stride": 2, "padding": 0}),
            _node("aap", "AdaptiveAvgPool1d", {"output_size": 5}),
            _node("amp", "AdaptiveMaxPool2d", {"output_height": 3, "output_width": 2}),
            _node("vol", "TensorCreate", {"shape": "1,2,5,6,4", "fill": "randn",
                                          "value": 0.0, "requires_grad": False}),
            _node("mp3", "MaxPool3d", {"kernel_size": 2, "stride": 2, "padding": 1}),
            *[_node(f"o-{n}", "GraphOutput", {"name": n, "description": ""})
              for n in ("seq", "img", "mp", "ap", "aap", "amp", "vol", "mp3")],
        ],
        "edges": [
            _trigger("start", "seq"),
            _trigger("start", "img"),
            _wire("seq", "tensor", "mp", "tensor"),
            _wire("seq", "tensor", "ap", "tensor"),
            _wire("seq", "tensor", "aap", "tensor"),
            _wire("img", "tensor", "amp", "tensor"),
            _trigger("start", "vol"),
            _wire("vol", "tensor", "mp3", "tensor"),
            *[_wire(n, "tensor", f"o-{n}", "value")
              for n in ("seq", "img", "mp", "ap", "aap", "amp", "vol", "mp3")],
        ],
    }
    script = await _export(test_client, graph)
    folder = tmp_path / "grader"
    folder.mkdir()
    # Like test_export_contract._run_like_a_grader (python -I, a grader's
    # environment), except that THIS checkout's backend goes first on
    # sys.path: a dev venv's editable install can point `app` at another
    # checkout, which would not have these nodes yet.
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
    answer = json.loads(_answer_line(run))

    def tensor(name):
        return torch.tensor(answer[name]["values"])

    seq, img = tensor("seq"), tensor("img")
    for name, module in (
        ("mp", nn.MaxPool1d(3, 2, 1)),
        ("ap", nn.AvgPool1d(2, 2)),
        ("aap", nn.AdaptiveAvgPool1d(5)),
    ):
        assert torch.allclose(tensor(name), module(seq), atol=1e-6), name
    assert torch.allclose(tensor("amp"), nn.AdaptiveMaxPool2d((3, 2))(img), atol=1e-6)
    assert torch.allclose(tensor("mp3"), nn.MaxPool3d(2, 2, 1)(tensor("vol")), atol=1e-6)
