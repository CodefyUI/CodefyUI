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
import concurrent.futures
import threading
import time
from typing import Any

import pytest

from app.core import graph_engine
from app.core import run_service as run_service_module
from app.core.execution_context import CancellationError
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
    # The service still admits exactly one cpu run at a time afterwards:
    # with two runs that both block, the second is QUEUED until the first
    # gives its slot back. (A cancellation that released the slot twice
    # would let the second start at once.)
    for event in (_gate.entered, _gate.release, _gate.returned):
        event.clear()
    first = await service.submit(_graph("_CooperativeBlocking"), name="first")
    assert await asyncio.to_thread(_gate.entered.wait, 10.0)
    second = await service.submit(_graph("_QuickSeeded"), name="second")
    assert first.status == STATUS_RUNNING
    assert second.status == "queued"
    assert (await store.get_run(second.run_id)).status == "queued"
    _gate.release.set()
    await _await_status(store, first.run_id, (STATUS_SUCCEEDED,))
    await _await_status(store, second.run_id, (STATUS_SUCCEEDED,))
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


# ── _await_node_call on its own: deterministic, driven by events ──────────


class _Ctx:
    """The one attribute ``_await_node_call`` reads from a context."""

    def __init__(self) -> None:
        self.cancelled = False


async def _drain_abandoned(releases: list[threading.Event]) -> None:
    for release in releases:
        release.set()
    deadline = time.monotonic() + 10.0
    while graph_engine.abandoned_node_calls() and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert graph_engine.abandoned_node_calls() == 0


async def test_abandoned_calls_cannot_starve_the_other_nodes_and_fail_fast_when_full():
    """Finding: abandoned calls used to keep default-executor threads, so
    enough Stops on hung downloads left no thread for ANY node. They now
    live in their own pool; ordinary nodes keep running, and an abandonable
    node that would only queue behind abandoned calls fails at once."""
    loop = asyncio.get_running_loop()
    # A default executor as small as it gets: one abandoned call on it
    # would be enough to starve every later node.
    loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(1))
    limit = graph_engine.ABANDONABLE_MAX_THREADS
    releases: list[threading.Event] = []
    try:
        for i in range(limit):
            entered, release = threading.Event(), threading.Event()
            releases.append(release)

            def stuck(entered=entered, release=release) -> str:
                entered.set()
                release.wait(30.0)
                return "late"

            ctx = _Ctx()
            task = asyncio.ensure_future(graph_engine._await_node_call(
                loop, stuck, ctx, True, f"stuck{i}"))
            assert await asyncio.to_thread(entered.wait, 10.0)
            ctx.cancelled = True
            with pytest.raises(CancellationError):
                await task
        assert graph_engine.abandoned_node_calls() == limit

        # An ordinary node still runs, on the default executor.
        quick = asyncio.ensure_future(graph_engine._await_node_call(
            loop, lambda: "ok", _Ctx(), False, "quick"))
        done, _ = await asyncio.wait({quick}, timeout=10.0)
        assert done and quick.result() == "ok"

        # Another abandonable node is refused at once, with a coded error.
        with pytest.raises(graph_engine.AbandonedCallsBusy) as refused:
            await graph_engine._await_node_call(
                loop, lambda: "never", _Ctx(), True, "next")
        assert refused.value.code == "background_calls_busy"
        assert refused.value.params == {"running": limit, "limit": limit}
    finally:
        await _drain_abandoned(releases)
    # Once they return, abandonable nodes run again.
    assert await graph_engine._await_node_call(
        loop, lambda: "again", _Ctx(), True, "again") == "again"


@pytest.mark.parametrize("outcome", ["value", "error"])
async def test_stop_wins_when_the_call_finishes_in_the_same_instant(
        monkeypatch, outcome):
    """Finding: a call that returned (or raised) just after Stop was
    delivered as a normal result, or as an ordinary error that went into the
    retry path. Stop now wins: the outcome is dropped."""
    # One long poll, so the only thing that can end the wait is the call
    # finishing; the stop flag is already set by then.
    monkeypatch.setattr(graph_engine, "_ABANDON_POLL_S", 60.0)
    loop = asyncio.get_running_loop()
    entered, release = threading.Event(), threading.Event()

    def call() -> str:
        entered.set()
        release.wait(30.0)
        if outcome == "error":
            raise RuntimeError("late error")
        return "late"

    ctx = _Ctx()
    task = asyncio.ensure_future(
        graph_engine._await_node_call(loop, call, ctx, True, "tie"))
    assert await asyncio.to_thread(entered.wait, 10.0)
    ctx.cancelled = True
    release.set()
    with pytest.raises(CancellationError):
        await task
    assert graph_engine.abandoned_node_calls() == 0


async def test_a_seeded_run_says_in_its_own_log_when_an_abandoned_call_is_alive(
        service, store):
    """Finding: a seeded run that starts while an abandoned call can still
    draw from the global RNGs was only logged on the server. The run now
    carries a ``seed_not_guaranteed`` warning the user sees."""
    stuck = await service.submit(_graph("_BlockingDataset"), name="stuck")
    assert await asyncio.to_thread(_gate.entered.wait, 10.0)
    await service.cancel(stuck.run_id)
    await _await_status(store, stuck.run_id, (STATUS_CANCELLED,))
    assert graph_engine.abandoned_node_calls() == 1

    seeded = await service.submit(_graph("_QuickSeeded"),
                                  options={"seed": 7}, name="seeded")
    await _await_status(store, seeded.run_id, (STATUS_SUCCEEDED,))
    warnings = [e.payload for e in await store.get_events(seeded.run_id)
                if e.type == "run_warning"]
    assert [w.get("kind") for w in warnings] == ["seed_not_guaranteed"], warnings

    # Without an abandoned call alive, a seeded run says nothing.
    await _drain_abandoned([_gate.release])
    clean = await service.submit(_graph("_QuickSeeded"),
                                 options={"seed": 7}, name="clean")
    await _await_status(store, clean.run_id, (STATUS_SUCCEEDED,))
    assert not [e for e in await store.get_events(clean.run_id)
                if e.type == "run_warning"]
