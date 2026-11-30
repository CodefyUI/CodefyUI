"""Tests for Detach, Clone and ToDevice."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from app.core.device_utils import get_available_devices
from app.nodes.tensor_ops.clone_node import CloneNode
from app.nodes.tensor_ops.detach_node import DetachNode
from app.nodes.tensor_ops.to_device_node import ToDeviceNode


@pytest.mark.parametrize("cls", [DetachNode, CloneNode, ToDeviceNode])
def test_metadata(cls):
    assert cls.CATEGORY == "Tensor Operations" and cls.DETAILS and cls.KEYWORDS


@pytest.mark.parametrize("shape", [(3,), (2, 4, 5)])
def test_detach_matches_torch(shape):
    x = torch.randn(*shape, requires_grad=True)
    out = DetachNode().execute({"tensor": x * 2}, {})["tensor"]
    assert torch.equal(out, (x * 2).detach()) and not out.requires_grad and out.grad_fn is None


@pytest.mark.parametrize("shape", [(3,), (2, 4, 5)])
def test_clone_matches_torch_and_keeps_grad(shape):
    x = torch.randn(*shape, requires_grad=True)
    out = CloneNode().execute({"tensor": x}, {})["tensor"]
    assert torch.equal(out, x.clone()) and out.data_ptr() != x.data_ptr()
    (out * 3).sum().backward()
    assert x.grad.eq(3).all()
    view = torch.zeros(3, 1).expand(3, 4)
    assert CloneNode().execute({"tensor": view}, {})["tensor"].is_contiguous()


@pytest.mark.parametrize("shape", [(3,), (2, 4)])
def test_to_device_cpu_and_auto(shape):
    x = torch.randn(*shape, requires_grad=True)
    out = ToDeviceNode().execute({"tensor": x}, {"device": "cpu"})["tensor"]
    assert torch.equal(out, x.to("cpu"))
    out.sum().backward()
    assert x.grad.eq(1).all()
    auto = ToDeviceNode().execute({"tensor": x}, {"device": "auto"}, context=SimpleNamespace(device="cpu"))
    assert auto["tensor"].device.type == "cpu"


def test_to_device_missing_device_is_a_clear_error():
    missing = next((d for d in ("cuda", "mps") if d not in get_available_devices()), None)
    if missing is None:
        pytest.skip("this machine has both cuda and mps")
    with pytest.raises(ValueError, match=f"no '{missing}' device; available: cpu"):
        ToDeviceNode().execute({"tensor": torch.zeros(2)}, {"device": missing})


def test_to_device_offers_the_shared_device_vocabulary():
    """The same options and text as every node-level ``device`` param, so the
    node API adds the per-card ``cuda:N`` forms (#135) to this one too."""
    from app.core.device_utils import DEVICE_PARAM_DESCRIPTION, DEVICE_PARAM_OPTIONS

    (param,) = ToDeviceNode.define_params()
    assert param.options == list(DEVICE_PARAM_OPTIONS)
    assert param.description == DEVICE_PARAM_DESCRIPTION
    assert param.advanced is False  # the node's only param stays in view


def test_to_device_an_index_past_the_last_card_is_a_clear_error(monkeypatch):
    """``cuda:7`` on a two-card machine names the cards rather than reaching
    torch, which would fail with a driver message (or, with no CUDA build,
    an unrelated one)."""
    import app.core.device_utils as du

    monkeypatch.setattr(du, "get_available_devices",
                        lambda: ["cpu", "cuda", "cuda:0", "cuda:1"])
    monkeypatch.setattr(du, "cuda_device_count", lambda: 2)
    with pytest.raises(ValueError, match="no 'cuda:7' device; available: cpu, cuda, cuda:0, cuda:1"):
        ToDeviceNode().execute({"tensor": torch.zeros(2)}, {"device": "cuda:7"})
