"""Graph save/load/rename/delete refusals carry a code (round 7, i18n).

``detail`` stays the English string every current client reads; ``code``
and ``params`` ride beside it at the top level of the body
(``core.coded_http``). These tests pin the code and the values, not the
English wording.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def graphs_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("app.config.settings.PROJECT_DIR", None)
    monkeypatch.setattr("app.config.settings.GRAPHS_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def project_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("app.config.settings.PROJECT_DIR", tmp_path)
    monkeypatch.setattr("app.config.settings.GRAPHS_DIR", tmp_path / "graphs")
    (tmp_path / "graphs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "layout").mkdir(parents=True, exist_ok=True)
    return tmp_path


def _graph(name="demo"):
    return {
        "name": name, "description": "",
        "nodes": [{"id": "a", "type": "Dataset", "position": {"x": 0, "y": 0},
                   "data": {"params": {"name": "MNIST"}}}],
        "edges": [], "presets": [], "segmentGroups": [],
    }


def _coded(resp, status, code):
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert isinstance(body["detail"], str) and body["detail"]
    assert body["code"] == code
    return body["params"]


async def test_load_of_a_missing_graph(test_client, graphs_dir):
    resp = await test_client.get("/api/graph/load/nope")
    assert _coded(resp, 404, "graph_not_found") == {"name": "nope"}


async def test_delete_of_a_missing_graph(test_client, graphs_dir):
    resp = await test_client.delete("/api/graph/nope")
    assert _coded(resp, 404, "graph_not_found") == {"name": "nope"}


async def test_rename_of_a_missing_graph(test_client, graphs_dir):
    resp = await test_client.post("/api/graph/rename", json={"from": "nope", "to": "x"})
    assert _coded(resp, 404, "graph_not_found") == {"name": "nope"}


async def test_rename_onto_a_taken_name(test_client, graphs_dir):
    for name in ("one", "two"):
        assert (await test_client.post("/api/graph/save", json=_graph(name))).status_code == 200
    resp = await test_client.post("/api/graph/rename", json={"from": "one", "to": "two"})
    assert _coded(resp, 409, "graph_name_taken") == {"name": "two"}


async def test_an_empty_name(test_client, graphs_dir):
    resp = await test_client.post("/api/graph/save", json=_graph(""))
    assert _coded(resp, 400, "graph_name_empty") == {}


async def test_a_name_too_long(test_client, graphs_dir):
    from app.api.routes_graph import NAME_LIMIT
    resp = await test_client.post("/api/graph/save", json=_graph("a" * (NAME_LIMIT + 5)))
    assert _coded(resp, 400, "graph_name_too_long") == {
        "limit": NAME_LIMIT, "length": NAME_LIMIT + 5}


async def test_a_reserved_name_in_project_mode(test_client, project_dir):
    resp = await test_client.post("/api/graph/save", json=_graph("x.graph"))
    assert _coded(resp, 400, "graph_name_reserved") == {"name": "x.graph"}


async def test_a_graph_saved_by_a_newer_version(test_client, graphs_dir,
                                                monkeypatch):
    from app.api import routes_graph
    from app.core.graph_storage import NewerStorageVersion

    real = routes_graph._store()

    class _Store:
        def __getattr__(self, name):
            return getattr(real, name)

        def read(self, *args, **kwargs):
            raise NewerStorageVersion("demo", 3)

    monkeypatch.setattr(routes_graph, "_store", lambda: _Store())
    resp = await test_client.get("/api/graph/load/demo")
    assert _coded(resp, 409, "graph_newer_version") == {
        "name": "demo", "version": "3"}


async def test_an_uncoded_refusal_keeps_its_old_shape(test_client, graphs_dir):
    resp = await test_client.get("/api/examples/load?path=does/not/exist")
    body = resp.json()
    assert isinstance(body["detail"], str)


async def test_an_example_that_does_not_exist(test_client):
    resp = await test_client.get("/api/examples/load?path=No/Such-Example")
    assert _coded(resp, 404, "example_not_found") == {"path": "No/Such-Example"}


async def test_an_example_from_a_plugin_not_installed(test_client):
    resp = await test_client.get("/api/examples/load?path=plugin:nope/x")
    assert _coded(resp, 404, "example_plugin_missing") == {"plugin": "nope"}


class _FakeService:
    def __init__(self, exc=None):
        self.exc = exc

    async def submit(self, graph, **kwargs):
        from app.core.run_service import normalize_graph
        if self.exc is not None:
            raise self.exc
        normalize_graph(graph)


async def test_rest_submit_of_an_empty_graph(test_client, monkeypatch):
    from app.api import routes_runs
    monkeypatch.setattr(routes_runs, "_get_service", lambda request: _FakeService())
    resp = await test_client.post("/api/runs", json={"graph": {"nodes": [], "edges": []}})
    assert _coded(resp, 400, "graph_empty") == {}


async def test_rest_submit_refused_by_the_cap(test_client, monkeypatch):
    from app.api import routes_runs
    from app.core.run_service import RunServiceUnavailable
    exc = RunServiceUnavailable("text", code="run_limit_reached", running=2, limit=2)
    monkeypatch.setattr(routes_runs, "_get_service", lambda request: _FakeService(exc))
    resp = await test_client.post(
        "/api/runs", json={"graph": {"nodes": [{"id": "a", "type": "X"}], "edges": []}})
    assert _coded(resp, 503, "run_limit_reached") == {"running": 2, "limit": 2}
