"""An empty graph name is refused, never stored as the graphs folder itself
(round 7, sec-files).

``sanitize_graph_name("")`` is ``""``, and a stem of ``""`` addresses the
graphs folder: in project mode ``GraphStore.folder("")`` IS ``graphs/``, and
``storage_of("")`` answered ``"dir"`` for it, so ``POST /api/graph/save``
with ``{"name": ""}`` wrote ``graphs/index.json``, ``graphs/edges.jsonl``
and ``graphs/nodes/`` into the root every other graph lives in, whatever the
project's format. In flat mode it wrote a hidden ``graphs/.json``.
"""

import pytest

from app.core.graph_storage import GraphStore

from .test_graph_storage_dir import _payload, project  # noqa: F401


@pytest.mark.asyncio
@pytest.mark.parametrize("fmt", ["dir", "file"])
async def test_project_save_with_an_empty_name_is_refused(project, test_client,  # noqa: F811
                                                          fmt):
    (project / "codefyui.project.toml").write_text(
        f'[project]\nname = "t"\n[storage]\ngraph_format = "{fmt}"\n')
    await test_client.post("/api/graph/save", json=_payload(name="keep"))
    before = sorted(p.name for p in (project / "graphs").iterdir())

    r = await test_client.post("/api/graph/save", json=_payload(name=""))
    assert r.status_code == 400, r.text

    assert sorted(p.name for p in (project / "graphs").iterdir()) == before
    names = [g["name"] for g in (await test_client.get("/api/graph/list")).json()]
    assert names == ["keep"]


@pytest.mark.asyncio
async def test_rename_to_an_empty_name_is_refused(project, test_client):  # noqa: F811
    await test_client.post("/api/graph/save", json=_payload(name="keep"))
    r = await test_client.post("/api/graph/rename", json={"from": "keep", "to": ""})
    assert r.status_code in (400, 422), r.text
    # A name that sanitizes to nothing is not possible (every character
    # becomes '_'), so the schema's min_length is the whole guard here.
    assert (await test_client.get("/api/graph/load/keep")).status_code == 200


@pytest.mark.asyncio
async def test_flat_save_with_an_empty_name_is_refused(test_client, tmp_path,
                                                       monkeypatch):
    monkeypatch.setattr("app.config.settings.PROJECT_DIR", None)
    monkeypatch.setattr("app.config.settings.GRAPHS_DIR", tmp_path)
    r = await test_client.post("/api/graph/save",
                               json={"name": "", "nodes": [], "edges": []})
    assert r.status_code == 400, r.text
    assert list(tmp_path.iterdir()) == []


def test_the_graphs_folder_is_never_a_graph(project):  # noqa: F811
    store = GraphStore.current()
    assert store.storage_of("") is None
