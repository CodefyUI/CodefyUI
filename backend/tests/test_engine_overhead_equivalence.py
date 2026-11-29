"""The engine's overhead cuts must not change what a run produces.

``graph_engine._seed_node_rngs`` replaces ``seeding.seed_rngs`` for the
per-node seed (it skips torch's lazy CUDA/XPU/MTIA seed queueing, which
records a stack trace per backend per node and can never run on a machine
without those backends). These tests pin that it leaves every generator in
the same state, and that a seeded graph run "before-style" (``seed_rngs``)
and "after-style" gives identical outputs, the identical event sequence and
identical cache behaviour.
"""

import random
from typing import Any

import numpy as np
import pytest
import torch

from app.core import graph_engine
from app.core.cache import ExecutionCache
from app.core.execution_context import ExecutionContext
from app.core.graph_engine import execute_graph
from app.core.node_base import BaseNode, DataType, PortDefinition
from app.core.node_registry import registry
from app.core.seeding import seed_rngs


def _rng_states() -> dict[str, Any]:
    states: dict[str, Any] = {
        "random": random.getstate(),
        "numpy": np.random.get_state()[1].tolist(),
        "torch": torch.get_rng_state().tolist(),
    }
    if torch.backends.mps.is_available():
        states["mps"] = torch.mps.get_rng_state().tolist()
    return states


@pytest.mark.parametrize("seed", [0, 1, 12345, 2 ** 32 + 7, -3])
def test_seed_node_rngs_matches_seed_rngs(seed):
    seed_rngs(seed)
    expected = _rng_states()
    random.random(), np.random.rand(), torch.rand(1)  # disturb every stream
    graph_engine._seed_node_rngs(seed)
    assert _rng_states() == expected


def test_seed_node_rngs_falls_back_when_a_lazy_backend_exists(monkeypatch):
    calls = []
    monkeypatch.setattr(graph_engine, "_lazy_seed_backends_absent",
                        lambda torch: False)
    monkeypatch.setattr(graph_engine, "seed_rngs", calls.append)
    graph_engine._seed_node_rngs(9)
    assert calls == [9]


class _DrawNode(BaseNode):
    """Draws from every global generator, so per-node seeding is visible."""

    NODE_NAME = "_OverheadDraw"
    CATEGORY = "Test"
    DESCRIPTION = "random draws"

    @classmethod
    def define_inputs(cls):
        return [PortDefinition(name="x", data_type=DataType.ANY, optional=True)]

    @classmethod
    def define_outputs(cls):
        return [PortDefinition(name="out", data_type=DataType.ANY)]

    def execute(self, inputs, params):
        return {"out": (random.random(), float(np.random.rand()),
                        torch.rand(3).tolist(), inputs.get("x"))}


@pytest.fixture(autouse=True)
def _register_draw_node():
    registry._nodes["_OverheadDraw"] = _DrawNode
    yield
    registry._nodes.pop("_OverheadDraw", None)


def _graph():
    nodes = [{"id": "start", "type": "Start", "data": {"params": {}}}]
    edges = []
    for i in range(6):
        nodes.append({"id": f"d{i}", "type": "_OverheadDraw",
                      "data": {"params": {}}})
        if i == 0:
            edges.append({"id": "t", "source": "start", "target": "d0",
                          "sourceHandle": "trigger", "type": "trigger"})
        else:
            edges.append({"id": f"e{i}", "source": f"d{i - 1}",
                          "target": f"d{i}", "sourceHandle": "out",
                          "targetHandle": "x"})
    return nodes, edges


async def _run(cache):
    events = []

    def on_progress(node_id, status, data):
        events.append((node_id, status, repr(data)))

    nodes, edges = _graph()
    out = await execute_graph(nodes, edges, on_progress=on_progress,
                              context=ExecutionContext(seed=7), cache=cache)
    return out, events


async def test_seeded_run_identical_before_and_after(monkeypatch):
    after_cache = ExecutionCache()
    after = [await _run(after_cache), await _run(after_cache)]

    monkeypatch.setattr(graph_engine, "_seed_node_rngs", seed_rngs)
    before_cache = ExecutionCache()
    before = [await _run(before_cache), await _run(before_cache)]

    assert after == before
    # The second run of each pair is served from the cache, the same way.
    assert after[0][1] != after[1][1]
    assert any(status == "cached" for _, status, _ in after[1][1])


def test_fast_seeding_falls_back_when_torch_moves_a_private_name(monkeypatch):
    """A torch release without ``mps._is_in_bad_fork`` still seeds every
    generator: the fast path hands over to ``seed_rngs``."""
    import random

    import torch

    from app.core import graph_engine
    from app.core.seeding import seed_rngs

    seed_rngs(1234)
    expected = (random.getstate(), torch.default_generator.get_state())

    def gone():
        raise AttributeError("module 'torch.mps' has no attribute '_is_in_bad_fork'")

    monkeypatch.setattr(graph_engine, "_lazy_seed_backends_absent", lambda _t: True)
    monkeypatch.setattr(torch.mps, "_is_in_bad_fork", gone)
    seed_rngs(99)  # move every generator away first
    graph_engine._seed_node_rngs(1234)
    assert random.getstate() == expected[0]
    assert torch.equal(torch.default_generator.get_state(), expected[1])
