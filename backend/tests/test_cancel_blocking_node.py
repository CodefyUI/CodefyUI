"""Cancel a run whose node is stuck in one blocking, non-interruptible call.

The case: a dataset node downloading or preparing data (Hugging Face
``datasets``, ``kagglehub``, a torchvision download) while offline. The call
sits in a network connect with retries for minutes, never reads
``context.should_stop()``, and cannot be interrupted from Python because it
runs in an executor thread. Before the fix, Stop only set the flag: the run
stayed ``running`` until the call returned, and a seeded run queued behind
it never started, because the seeded run waits for the gate the stuck run
still held.

A node that declares ``ABANDON_ON_CANCEL = True`` is now abandoned once
Stop is pressed: the engine stops awaiting its thread, the run files
``cancelled`` and gives back its slot and the seeded-run gate, and the
thread's late result, whenever it comes, is dropped.

The blocking call here is a ``threading.Event`` the test controls, so
nothing touches the network.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest

from app.core import run_service as run_service_module
from app.core.db import Database
from app.core.node_base import BaseNode, DataType, PortDefinition
from app.core.node_registry import registry
from app.core.run_service import QueueLimits, RunService
from app.core.run_store import (
    STATUS_CANCELLED,
    STATUS_RUNNING,
    STATUS_SUCCEEDED,
    RunStore,
)


class _Gate:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.returned = threading.Event()


_gate = _Gate()


class _BlockingDatasetNode(BaseNode):
    """Stands in for ``load_dataset`` hanging on an offline connect."""

    NODE_NAME = "_BlockingDataset"
    CATEGORY = "Test"
    DESCRIPTION = "Blocks on an event the test controls"
    ABANDON_ON_CANCEL = True
    cacheable = False

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return []

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="value", data_type=DataType.ANY)]

    def execute(self, inputs: dict[str, Any],
                params: dict[str, Any]) -> dict[str, Any]:
        gate = _gate
        gate.entered.set()
        # Bounded only as a safety net, so a broken test fails instead of
        # hanging the suite.
        gate.release.wait(timeout=30.0)
        gate.returned.set()
        return {"value": "late"}


class _CooperativeBlockingNode(_BlockingDatasetNode):
    """Same block, but without the opt-in: the engine must keep waiting."""

    NODE_NAME = "_CooperativeBlocking"
    ABANDON_ON_CANCEL = False


class _QuickNode(BaseNode):
    NODE_NAME = "_QuickSeeded"
    CATEGORY = "Test"
    DESCRIPTION = "Returns at once"

    @classmethod
    def define_inputs(cls) -> list[PortDefinition]:
        return []

    @classmethod
    def define_outputs(cls) -> list[PortDefinition]:
        return [PortDefinition(name="value", data_type=DataType.ANY)]

    def execute(self, inputs: dict[str, Any],
                params: dict[str, Any]) -> dict[str, Any]:
        return {"value": 1}


_NODES = {
    "_BlockingDataset": _BlockingDatasetNode,
    "_CooperativeBlocking": _CooperativeBlockingNode,
    "_QuickSeeded": _QuickNode,
}


@pytest.fixture(autouse=True)
def _register():
    global _gate
    _gate = _Gate()
    registry._nodes.update(_NODES)
    yield
    _gate.release.set()
    for name in _NODES:
        registry._nodes.pop(name, None)


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    monkeypatch.setattr(run_service_module, "resolve_device",
                        lambda requested: "cpu")


@pytest.fixture
def store(tmp_path):
    database = Database(tmp_path / "codefyui.db")
    database.connect()
    try:
        yield RunStore(database)
    finally:
        database.close()


@pytest.fixture
async def service(store):
    svc = RunService(store, shutdown_grace_s=5.0,
                     limits=QueueLimits(cpu=1, gpu=1, interactive=2))
    try:
        yield svc
    finally:
        _gate.release.set()
        await svc.shutdown()


def _graph(node_type: str) -> dict[str, Any]:
    return {
        "nodes": [
            {"id": "start", "type": "Start", "data": {"params": {}}},
            {"id": "n", "type": node_type, "data": {"params": {}}},
        ],
        "edges": [
            {"id": "et", "source": "start", "target": "n",
             "sourceHandle": "trigger", "type": "trigger"},
        ],
    }


async def _await_status(store: RunStore, run_id: str, statuses: tuple,
                        *, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = await store.get_run(run_id)
        if record is not None and record.status in statuses:
            return record
        await asyncio.sleep(0.02)
    record = await store.get_run(run_id)
    raise AssertionError(
        f"run {run_id} is {record.status if record else None!r}, "
        f"wanted {statuses} within {timeout}s")


async def test_cancel_abandons_a_stuck_dataset_node_and_frees_the_queue(
        service, store):
    stuck = await service.submit(_graph("_BlockingDataset"),
                                 options={"seed": 7}, name="stuck")
    assert await asyncio.to_thread(_gate.entered.wait, 10.0)
    # A seeded run behind it: waits for the slot and the seeded-run gate.
    behind = await service.submit(_graph("_QuickSeeded"),
                                  options={"seed": 7}, name="behind")

    t0 = time.monotonic()
    outcome = await service.cancel(stuck.run_id)
    assert outcome is not None and outcome.cancelled

    # (a) terminal and cancelled promptly, while the call is still blocked.
    record = await _await_status(store, stuck.run_id, (STATUS_CANCELLED,),
                                 timeout=5.0)
    assert time.monotonic() - t0 < 5.0
    assert not _gate.returned.is_set()
    assert record.finished_at is not None

    # (b) the seeded run queued behind it starts and finishes.
    await _await_status(store, behind.run_id, (STATUS_SUCCEEDED,),
                        timeout=10.0)

    # (c) the late return is dropped: no flip, no second slot release.
    _gate.release.set()
    assert await asyncio.to_thread(_gate.returned.wait, 10.0)
    await asyncio.sleep(0.3)
    after = await store.get_run(stuck.run_id)
    assert after.status == STATUS_CANCELLED
    assert after.finished_at == record.finished_at
    # The service still admits exactly one cpu run at a time afterwards.
    again = await service.submit(_graph("_QuickSeeded"),
                                 options={"seed": 7}, name="again")
    await _await_status(store, again.run_id, (STATUS_SUCCEEDED,))
    assert not service._runs


async def test_a_node_without_the_opt_in_is_still_awaited(service, store):
    """Training-style nodes poll ``should_stop`` and write an interrupt
    checkpoint on the way out; abandoning them would lose it. Without the
    opt-in the engine keeps the old cooperative wait."""
    run = await service.submit(_graph("_CooperativeBlocking"), name="coop")
    assert await asyncio.to_thread(_gate.entered.wait, 10.0)
    await service.cancel(run.run_id)
    await asyncio.sleep(1.5)
    record = await store.get_run(run.run_id)
    assert record.status == STATUS_RUNNING
    _gate.release.set()
    await _await_status(store, run.run_id, (STATUS_CANCELLED,))


def test_the_downloading_dataset_nodes_opt_in():
    from app.nodes.data.dataset_node import DatasetNode
    from app.nodes.data.huggingface_dataset_node import HuggingFaceDatasetNode
    from app.nodes.data.kaggle_dataset_node import KaggleDatasetNode
    from app.nodes.llm.text_corpus_dataset_node import TextCorpusDatasetNode

    for cls in (DatasetNode, HuggingFaceDatasetNode, KaggleDatasetNode,
                TextCorpusDatasetNode):
        assert cls.ABANDON_ON_CANCEL is True, cls.__name__
