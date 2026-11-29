"""Every layer added in round 7: the canvas node and the same layer built by
SequentialModel give the same output on the same input, in train and eval.

The layer is built the way the Layers Editor imports a canvas node: the
node's own params, translated as ``translateCanvasParams`` does
(normalized_shape to an int or list, output_height/width to output_size).
Trainable layers get the node's weights through a strict state-dict load, so
this also checks the two modules have the same structure. Differences that
are on purpose are asserted here and documented in the node's DETAILS.
"""

from __future__ import annotations

import warnings

import pytest
import torch

from app.core.execution_context import ExecutionContext
from app.core.node_state_store import NodeStateStore
from app.nodes.cnn.adaptive_avgpool1d_node import AdaptiveAvgPool1dNode
from app.nodes.cnn.adaptive_maxpool2d_node import AdaptiveMaxPool2dNode
from app.nodes.cnn.avgpool1d_node import AvgPool1dNode
from app.nodes.cnn.conv3d_node import Conv3dNode
from app.nodes.cnn.conv_transpose1d_node import ConvTranspose1dNode
from app.nodes.cnn.dropout2d_node import Dropout2dNode
from app.nodes.cnn.maxpool1d_node import MaxPool1dNode
from app.nodes.cnn.maxpool3d_node import MaxPool3dNode
from app.nodes.cnn.pixel_shuffle_node import PixelShuffleNode
from app.nodes.normalization.rmsnorm_node import RMSNormNode
from app.nodes.rnn.rnn_node import RNNNode
from app.nodes.utility.identity_node import IdentityNode
from app.nodes.utility.sequential_node import _build_layer


def _translate(layer_type: str, params: dict) -> dict:
    out = dict(params)
    if layer_type == "RMSNorm":
        dims = [int(d) for d in str(out["normalized_shape"]).split(",")]
        out["normalized_shape"] = dims[0] if len(dims) == 1 else dims
    if layer_type == "AdaptiveMaxPool2d":
        h, w = out.pop("output_height", 1), out.pop("output_width", 1)
        out["output_size"] = h if h == w else [h, w]
    return out


def _defaults(node_cls) -> dict:
    return {p.name: p.default for p in node_cls.define_params()}


# (layer type, node class, param overrides, input shape, output port)
CASES = [
    ("Conv3d", Conv3dNode, {}, (2, 1, 4, 5, 6), "tensor"),
    ("ConvTranspose1d", ConvTranspose1dNode, {}, (2, 64, 7), "tensor"),
    ("MaxPool1d", MaxPool1dNode, {}, (2, 3, 8), "tensor"),
    ("AvgPool1d", AvgPool1dNode, {"padding": 1, "kernel_size": 3}, (2, 3, 8), "tensor"),
    ("MaxPool3d", MaxPool3dNode, {}, (2, 3, 4, 4, 6), "tensor"),
    ("AdaptiveAvgPool1d", AdaptiveAvgPool1dNode, {"output_size": 3}, (2, 3, 8), "tensor"),
    ("AdaptiveMaxPool2d", AdaptiveMaxPool2dNode, {"output_height": 2, "output_width": 3}, (2, 3, 6, 6), "tensor"),
    ("Dropout2d", Dropout2dNode, {}, (2, 8, 4, 5), "tensor"),
    ("PixelShuffle", PixelShuffleNode, {}, (2, 8, 3, 4), "tensor"),
    ("RMSNorm", RMSNormNode, {"normalized_shape": "4,8"}, (2, 4, 8), "tensor"),
    ("RNN", RNNNode, {"input_size": 3, "hidden_size": 5, "num_layers": 2,
                      "bidirectional": True}, (2, 4, 3), "output"),
    ("Identity", IdentityNode, {}, (2, 3), "tensor"),
]


@pytest.mark.parametrize("train", [True, False], ids=["train", "eval"])
@pytest.mark.parametrize("layer_type,node_cls,overrides,shape,port", CASES, ids=[c[0] for c in CASES])
def test_node_and_sequential_layer_agree(layer_type, node_cls, overrides, shape, port, train):
    params = {**_defaults(node_cls), **overrides}
    node = node_cls()
    ctx = ExecutionContext(graph_id="g", weights_persistent=True,
                           node_state_store=NodeStateStore(), current_node_id="n")
    layer = _build_layer({"type": layer_type, **_translate(layer_type, params)})
    if hasattr(node, "get_or_build_module"):
        module = node.get_or_build_module(ctx, params)
        # RNNBlock holds its nn.RNN as .rnn; the canvas node holds it bare.
        getattr(layer, "rnn", layer).load_state_dict(module.state_dict(), strict=True)
        module.train(train)
    layer.train(train)

    torch.manual_seed(0)
    x = torch.randn(*shape)
    kwargs = {"context": ctx} if hasattr(node, "get_or_build_module") else {}
    torch.manual_seed(1)
    got = node.execute({"tensor": x}, params, **kwargs)[port]
    torch.manual_seed(1)
    want = layer(x)

    if layer_type == "Dropout2d" and not train:
        # On purpose (DETAILS): the canvas node is rebuilt in training mode on
        # every run; the layer follows the model's eval state.
        assert torch.equal(want, x)
        assert (got == 0).any()
        return
    assert got.shape == want.shape
    assert torch.allclose(got, want, atol=1e-6)


def test_dropout2d_reads_a_3d_input_differently_on_purpose():
    """The node reads (C, H, W) as one image and drops whole channels; inside
    a model the input is a batch, and nn.Dropout2d reads 3-D as (N, C, L)."""
    x = torch.ones(4, 5, 6)
    torch.manual_seed(0)
    node_out = Dropout2dNode().execute({"tensor": x}, {"p": 0.5})["tensor"]
    for c in range(4):
        assert node_out[c].eq(0).all() or node_out[c].eq(2).all()
    layer = _build_layer({"type": "Dropout2d", "p": 0.5}).train()
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        layer_out = layer(x)
    for n in range(4):
        for c in range(5):
            row = layer_out[n, c]
            assert row.eq(0).all() or row.eq(2).all()
    assert "(N, C, L)" in Dropout2dNode.DETAILS


def test_rmsnorm_eps_default_differs_from_the_editor_on_purpose():
    """The editor's RMSNorm has no eps field, so it builds nn.RMSNorm's
    default (eps=None); the node defaults to 1e-6. Both are in DETAILS."""
    layer = _build_layer({"type": "RMSNorm", "normalized_shape": 8})
    assert layer.eps is None
    assert _defaults(RMSNormNode)["eps"] == 1e-6
    assert "eps" in RMSNormNode.DETAILS and "layer editor" in RMSNormNode.DETAILS
