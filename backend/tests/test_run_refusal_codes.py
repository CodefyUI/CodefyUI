"""Run refusals carry a stable code and named values (round 7, i18n).

The editor words a refusal it knows in its user's language
(``frontend/src/utils/runReasons.ts`` ``runRefusalText``); the English
message stays the exception's text for the API, the CLI and older clients.
These tests pin the code and the values, never the English wording.
"""

from __future__ import annotations

import pytest

from app.core.cache import ExecutionCache
from app.core.db import Database
from app.core.run_service import (
    InteractiveSession,
    RunService,
    RunServiceUnavailable,
    RunSubmitError,
    normalize_graph,
    refusal_fields,
)
from app.core.run_store import RunStore


@pytest.fixture
async def service(tmp_path):
    database = Database(tmp_path / "runs.db")
    database.connect()
    svc = RunService(RunStore(database), shutdown_grace_s=1.0)
    try:
        yield svc
    finally:
        await svc.shutdown()


def test_the_interactive_cap_names_how_many_run_and_the_limit(service):
    cap = max(1, service._limits.interactive)
    service._interactive_inflight = cap
    with pytest.raises(RunServiceUnavailable) as info:
        service._admit_interactive(None)
    assert info.value.code == "run_limit_reached"
    assert info.value.params == {"running": cap, "limit": cap}
    # Refused without taking a slot.
    assert service._interactive_inflight == cap


def test_a_busy_session_names_its_run(service):
    session = InteractiveSession(cache=ExecutionCache())
    service._interactive_sessions[service._session_key(session)] = "run-1"
    with pytest.raises(RunServiceUnavailable) as info:
        service._admit_interactive(session)
    assert info.value.code == "session_busy"
    assert info.value.params == {"run": "run-1"}


def test_a_busy_session_before_its_run_has_an_id(service):
    session = InteractiveSession(cache=ExecutionCache())
    service._interactive_sessions[service._session_key(session)] = ""
    with pytest.raises(RunServiceUnavailable) as info:
        service._admit_interactive(session)
    assert info.value.code == "session_busy"
    assert info.value.params == {"run": None}


async def test_a_project_switch_refuses_with_its_code(service):
    service.close_for_switch("the project is being switched")
    with pytest.raises(RunServiceUnavailable) as info:
        await service.submit({"nodes": [{"id": "a", "type": "X"}], "edges": []})
    assert info.value.code == "project_switching"
    assert info.value.params == {}


async def test_a_server_shutting_down_refuses_with_its_code(service):
    service._shutting_down = True
    with pytest.raises(RunServiceUnavailable) as info:
        await service.submit({"nodes": [{"id": "a", "type": "X"}], "edges": []})
    assert info.value.code == "server_shutting_down"
    service._shutting_down = False


def test_an_empty_graph_is_nothing_to_run():
    with pytest.raises(RunSubmitError) as info:
        normalize_graph({"nodes": [], "edges": []})
    assert info.value.code == "graph_empty"
    assert info.value.params == {}


def test_an_uncoded_refusal_has_no_code():
    with pytest.raises(RunSubmitError) as info:
        normalize_graph({"nodes": "nope"})
    assert info.value.code is None
    assert refusal_fields(info.value) == {}


def test_refusal_fields_copies_code_and_params():
    exc = RunServiceUnavailable("text", code="run_limit_reached",
                                running=2, limit=2)
    fields = refusal_fields(exc)
    assert fields == {"code": "run_limit_reached",
                      "params": {"running": 2, "limit": 2}}
    fields["params"]["running"] = 9
    assert exc.params["running"] == 2
    # The message is unchanged for every reader of the text.
    assert str(exc) == "text"
