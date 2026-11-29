"""GET /api/examples/load answers a bad path with a 4xx, never a 500, and
never reads outside the examples folder (round 7, sec-files)."""

import pytest


@pytest.fixture
def examples(tmp_path, monkeypatch):
    root = tmp_path / "examples"
    (root / "ok").mkdir(parents=True)
    (root / "ok" / "graph.json").write_text('{"nodes": [], "edges": []}')
    (root / "dir_not_file" / "graph.json").mkdir(parents=True)
    (root / "broken").mkdir()
    (root / "broken" / "graph.json").write_text("{not json")
    for name, text in (("null", "null"), ("list", "[]"), ("number", "42"),
                       ("string", '"graph"')):
        (root / name).mkdir()
        (root / name / "graph.json").write_text(text)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "graph.json").write_text('{"secret": true}')
    monkeypatch.setattr("app.config.settings.EXAMPLES_DIR", root)
    return root, outside


@pytest.mark.asyncio
async def test_a_good_example_still_loads(test_client, examples):
    resp = await test_client.get("/api/examples/load", params={"path": "ok"})
    assert resp.status_code == 200
    assert resp.json() == {"nodes": [], "edges": []}


@pytest.mark.asyncio
@pytest.mark.parametrize("path,status", [
    ("a" * 300, 404),          # ENAMETOOLONG from exists(): was a 500
    ("dir_not_file", 404),     # graph.json is a folder: was a 500
    ("broken", 422),           # not JSON: was a 500
    ("null", 422),             # JSON but not a graph object: was a 200
    ("list", 422),
    ("number", 422),
    ("string", 422),
])
async def test_bad_examples_are_4xx(test_client, examples, path, status):
    resp = await test_client.get("/api/examples/load", params={"path": path})
    assert resp.status_code == status, resp.text


@pytest.mark.asyncio
async def test_a_symlink_out_is_refused(test_client, examples):
    root, outside = examples
    try:
        (root / "leak").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("this platform cannot create symlinks here")
    resp = await test_client.get("/api/examples/load", params={"path": "leak"})
    assert resp.status_code == 400
    assert "secret" not in resp.text


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["..\\outside", "C:\\outside", "C:/outside",
                                  "ok\x00", "/abs", "%2e%2e/outside"])
async def test_windows_shaped_paths_never_reach_outside(test_client, examples,
                                                        path):
    resp = await test_client.get("/api/examples/load", params={"path": path})
    assert resp.status_code in (400, 404)
    assert "secret" not in resp.text
