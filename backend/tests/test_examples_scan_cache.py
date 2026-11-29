"""The examples listing caches its parse per tree and re-reads on any change.

``GET /api/examples/list`` and ``/tags`` used to read and parse every
``graph.json`` on every request. They now keep the last parse of each tree
keyed by the tree's signature (every ``graph.json`` with its inode, size,
mtime and ctime). These tests pin the invalidation: an edit, an addition, a removal,
an atomic replace and a different tree (another project, another pack) all
show up on the next request, and a caller mutating what it got back does not
change what the next caller gets.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from app.api import routes_examples
from app.config import settings


@pytest.fixture
def examples_root(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "examples"
    root.mkdir()
    monkeypatch.setattr(settings, "EXAMPLES_DIR", root)
    routes_examples.clear_examples_cache()
    yield root
    routes_examples.clear_examples_cache()


def _write(root: Path, rel: str, name: str, *, nodes: int = 0) -> Path:
    directory = root / rel
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "graph.json"
    path.write_text(json.dumps({
        "name": name, "description": "",
        "nodes": [{"id": f"n{i}", "type": "Print"} for i in range(nodes)],
        "edges": [],
    }), encoding="utf-8")
    return path


def _bump_mtime(path: Path) -> None:
    """Move the mtime forward so a same-size rewrite is visible on coarse clocks."""
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))


def _builtin(root: Path) -> dict[str, dict]:
    return {e["path"]: e for e in routes_examples._scan_examples(root, "builtin")}


def test_unchanged_tree_is_served_from_cache(examples_root, monkeypatch):
    _write(examples_root, "A/One", "One")
    assert _builtin(examples_root)["A/One"]["name"] == "One"

    calls = []
    real = routes_examples._parse_examples
    monkeypatch.setattr(routes_examples, "_parse_examples",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    assert _builtin(examples_root)["A/One"]["name"] == "One"
    assert calls == []


def test_edit_add_remove_and_replace_are_seen(examples_root):
    one = _write(examples_root, "A/One", "One", nodes=1)
    assert _builtin(examples_root)["A/One"]["node_count"] == 1

    # Edit in place, same length, mtime moved: re-read.
    one.write_text(one.read_text(encoding="utf-8").replace('"One"', '"Uno"'),
                   encoding="utf-8")
    _bump_mtime(one)
    assert _builtin(examples_root)["A/One"]["name"] == "Uno"

    # A new example appears.
    _write(examples_root, "B/Two", "Two")
    assert set(_builtin(examples_root)) == {"A/One", "B/Two"}

    # Atomic replace (write elsewhere, rename over): new inode, re-read.
    tmp = examples_root / "A" / "One" / "graph.json.tmp"
    tmp.write_text(json.dumps({"name": "Replaced", "nodes": [], "edges": []}),
                   encoding="utf-8")
    os.replace(tmp, one)
    assert _builtin(examples_root)["A/One"]["name"] == "Replaced"

    # Removed.
    (examples_root / "B" / "Two" / "graph.json").unlink()
    assert set(_builtin(examples_root)) == {"A/One"}


def test_another_tree_is_another_entry(tmp_path, examples_root, monkeypatch):
    _write(examples_root, "A/One", "One")
    other = tmp_path / "other"
    _write(other, "Z/Zed", "Zed")
    assert set(_builtin(examples_root)) == {"A/One"}
    monkeypatch.setattr(settings, "EXAMPLES_DIR", other)
    assert [e["path"] for e in routes_examples._all_examples()
            if e["source"] == "builtin"] == ["Z/Zed"]


def test_callers_get_a_copy(examples_root):
    _write(examples_root, "A/One", "One")
    first = routes_examples._scan_examples(examples_root, "builtin")
    first[0]["name"] = "mutated"
    first[0]["tags"].append("mutated")
    first.clear()
    again = routes_examples._scan_examples(examples_root, "builtin")
    assert again[0]["name"] == "One"
    assert "mutated" not in again[0]["tags"]


async def test_routes_reflect_an_edit_between_requests(test_client, examples_root):
    _write(examples_root, "A/One", "One")
    r1 = await test_client.get("/api/examples/list")
    assert r1.status_code == 200
    assert [e["name"] for e in r1.json() if e["source"] == "builtin"] == ["One"]
    _write(examples_root, "B/Two", "Two")
    r2 = await test_client.get("/api/examples/list")
    assert sorted(e["name"] for e in r2.json() if e["source"] == "builtin") == ["One", "Two"]
    tags = await test_client.get("/api/examples/tags")
    assert tags.status_code == 200
    assert {t["id"]: t["count"] for t in tags.json()["main_tags"]}.get("other", 0) >= 2


def test_a_same_size_rewrite_with_its_mtime_put_back_is_seen(examples_root):
    """r7 xreview 18: a rewrite to the same size whose mtime is restored (a
    sync tool, ``touch -r``) left inode, size and mtime as they were, and
    the cache kept serving the old graph. Setting the mtime moves the
    ctime, which the signature now carries (POSIX only: on Windows st_ctime
    is the creation time)."""
    if os.name == "nt":
        pytest.skip("st_ctime is the creation time on Windows")
    path = _write(examples_root, "A/One", "One")
    st = path.stat()
    assert _builtin(examples_root)["A/One"]["name"] == "One"
    path.write_text(path.read_text(encoding="utf-8").replace("One", "Two"),
                    encoding="utf-8")
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (st.st_size, st.st_mtime_ns)
    assert _builtin(examples_root)["A/One"]["name"] == "Two"


def test_a_graph_linked_from_outside_the_tree_is_not_listed(tmp_path, examples_root):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "graph.json").write_text('{"name": "Secret name"}', encoding="utf-8")
    _write(examples_root, "A/One", "One")
    try:
        (examples_root / "A" / "Leak").symlink_to(outside, target_is_directory=True)
        (examples_root / "A" / "File").mkdir()
        (examples_root / "A" / "File" / "graph.json").symlink_to(outside / "graph.json")
    except (OSError, NotImplementedError):
        pytest.skip("this platform cannot create symlinks here")
    listed = _builtin(examples_root)
    assert set(listed) == {"A/One"}
