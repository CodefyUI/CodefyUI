"""Tests for ActivationNode."""

from __future__ import annotations

import pytest
import torch

from app.nodes.cnn.activation_node import ActivationNode


def _run(tensor, **params):
    return ActivationNode().execute({"tensor": tensor}, params)


def test_node_metadata():
    assert ActivationNode.NODE_NAME == "Activation"
    assert ActivationNode.CATEGORY == "CNN"
    options = [p for p in ActivationNode.define_params() if p.name == "function"][0].options
    assert "relu" in options
    assert "gelu" in options


def test_relu_clamps_negative_to_zero():
    x = torch.tensor([-1.0, 0.0, 1.0])
    res = _run(x, function="relu")
    assert torch.allclose(res["tensor"], torch.tensor([0.0, 0.0, 1.0]))


def test_relu_is_default():
    x = torch.tensor([-1.0, 2.0])
    res = _run(x)
    assert torch.allclose(res["tensor"], torch.tensor([0.0, 2.0]))


def test_sigmoid_in_zero_one():
    x = torch.tensor([-100.0, 0.0, 100.0])
    res = _run(x, function="sigmoid")
    assert torch.isclose(res["tensor"][0], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(res["tensor"][1], torch.tensor(0.5))
    assert torch.isclose(res["tensor"][2], torch.tensor(1.0), atol=1e-6)


def test_tanh_in_minus_one_to_one():
    x = torch.tensor([-100.0, 0.0, 100.0])
    res = _run(x, function="tanh")
    assert torch.isclose(res["tensor"][0], torch.tensor(-1.0), atol=1e-6)
    assert torch.isclose(res["tensor"][1], torch.tensor(0.0))
    assert torch.isclose(res["tensor"][2], torch.tensor(1.0), atol=1e-6)


def test_leaky_relu_keeps_small_negative():
    x = torch.tensor([-10.0, 5.0])
    res = _run(x, function="leaky_relu")
    # negative_slope=0.01 default
    assert torch.isclose(res["tensor"][0], torch.tensor(-0.1))
    assert torch.isclose(res["tensor"][1], torch.tensor(5.0))


def test_gelu_smooth_near_origin():
    x = torch.tensor([0.0])
    res = _run(x, function="gelu")
    assert torch.isclose(res["tensor"], torch.tensor(0.0))


def test_silu_x_times_sigmoid_x():
    x = torch.tensor([1.0, 2.0])
    res = _run(x, function="silu")
    expected = x * torch.sigmoid(x)
    assert torch.allclose(res["tensor"], expected)


def test_softmax_normalizes_along_last_dim():
    x = torch.tensor([1.0, 2.0, 3.0])
    res = _run(x, function="softmax")
    assert torch.isclose(res["tensor"].sum(), torch.tensor(1.0))


def test_elu_smooth_negative():
    x = torch.tensor([-1.0, 1.0])
    res = _run(x, function="elu")
    # elu(-1) = exp(-1) - 1 ≈ -0.6321
    assert res["tensor"][0] < 0
    assert res["tensor"][0] > -1
    assert res["tensor"][1] == 1.0


def test_unknown_function_raises():
    with pytest.raises(ValueError, match="Unsupported"):
        _run(torch.zeros(3), function="bogus")


def test_preserves_shape():
    x = torch.randn(2, 3, 4)
    res = _run(x, function="relu")
    assert res["tensor"].shape == x.shape


# ── round 7: the eight added functions and softmax's dim ─────────────────

_ADDED = {
    "log_softmax": lambda x: torch.nn.functional.log_softmax(x, dim=-1),
    "softplus": torch.nn.functional.softplus,
    "softsign": torch.nn.functional.softsign,
    "hardtanh": torch.nn.functional.hardtanh,
    "hardsigmoid": torch.nn.functional.hardsigmoid,
    "relu6": torch.nn.functional.relu6,
    "logsigmoid": torch.nn.functional.logsigmoid,
    "tanhshrink": torch.nn.functional.tanhshrink,
}


@pytest.mark.parametrize("function", sorted(_ADDED))
@pytest.mark.parametrize("shape", [(7,), (2, 3, 5)])
def test_added_function_matches_torch(function, shape):
    torch.manual_seed(0)
    x = torch.randn(*shape) * 4
    out = ActivationNode().execute({"tensor": x}, {"function": function})["tensor"]
    assert out.shape == x.shape
    assert torch.allclose(out, _ADDED[function](x))


@pytest.mark.parametrize("function", sorted(_ADDED))
def test_added_function_passes_gradients(function):
    torch.manual_seed(1)
    x = (torch.randn(4, 3) * 2).requires_grad_()
    ActivationNode().execute({"tensor": x}, {"function": function})["tensor"].sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_every_option_is_implemented():
    options = [p for p in ActivationNode.define_params() if p.name == "function"][0].options
    x = torch.randn(2, 3)
    for function in options:
        ActivationNode().execute({"tensor": x}, {"function": function})


@pytest.mark.parametrize("function", ["softmax", "log_softmax"])
def test_softmax_dim_is_applied(function):
    torch.manual_seed(2)
    x = torch.randn(2, 3, 4)
    out = ActivationNode().execute({"tensor": x}, {"function": function, "dim": 1})["tensor"]
    ref = getattr(torch.nn.functional, function)(x, dim=1)
    assert torch.allclose(out, ref)


def test_softmax_default_dim_is_still_the_last():
    x = torch.randn(3, 4)
    out = ActivationNode().execute({"tensor": x}, {"function": "softmax"})["tensor"]
    assert torch.allclose(out.sum(dim=-1), torch.ones(3))


def test_softmax_dim_out_of_range_names_the_param():
    with pytest.raises(ValueError, match="Activation dim: 5"):
        ActivationNode().execute({"tensor": torch.randn(2, 3)}, {"function": "softmax", "dim": 5})


def test_a_hidden_dim_leftover_does_not_break_relu():
    x = torch.randn(2, 3)
    out = ActivationNode().execute({"tensor": x}, {"function": "relu", "dim": 99})["tensor"]
    assert torch.equal(out, torch.relu(x))


@pytest.mark.parametrize("raw", [1.9, "0.5", True])
def test_softmax_dim_refuses_a_fraction_instead_of_truncating(raw):
    with pytest.raises(ValueError, match="Activation dim: .* not a whole number"):
        ActivationNode().execute({"tensor": torch.randn(2, 3)}, {"function": "softmax", "dim": raw})


def test_softmax_dim_takes_a_whole_float_or_string():
    x = torch.randn(2, 3)
    for raw in (0, 0.0, "0"):
        out = ActivationNode().execute({"tensor": x}, {"function": "softmax", "dim": raw})["tensor"]
        assert torch.allclose(out.sum(dim=0), torch.ones(3))
