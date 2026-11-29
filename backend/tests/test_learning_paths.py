"""Learning Paths: the shipped curriculum file and ``GET /api/examples/learning-paths``."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from app.config import settings
from app.core.learning_paths import LANGUAGES, load_learning_paths, parse_learning_paths

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXAMPLES_ROOT = _REPO_ROOT / "examples"
_FILE = _EXAMPLES_ROOT / "learning_paths.json"


def _shipped() -> dict:
    return json.loads(_FILE.read_text(encoding="utf-8"))


def _texts(node):
    """Every bilingual text object anywhere under *node*."""
    if isinstance(node, dict):
        if set(node) == set(LANGUAGES):
            yield node
            return
        for value in node.values():
            yield from _texts(value)
    elif isinstance(node, list):
        for value in node:
            yield from _texts(value)


# ── the shipped file ──────────────────────────────────────────────────────

def test_shipped_file_validates():
    parsed = parse_learning_paths(_shipped())
    assert 3 <= len(parsed.paths) <= 4
    for path in parsed.paths:
        assert 4 <= len(path.lessons) <= 7, path.id


def test_every_lesson_points_at_an_existing_example():
    for path in _shipped()["paths"]:
        for lesson in path["lessons"]:
            graph = _EXAMPLES_ROOT / lesson["example"] / "graph.json"
            assert graph.is_file(), f"{path['id']}/{lesson['id']}: {lesson['example']}"


def test_every_text_has_both_languages():
    data = _shipped()
    texts = list(_texts(data["paths"]))
    # title + summary per path; title, objectives, try, check q/a per lesson
    expected = sum(
        2 + sum(1 + len(ls_["objectives"]) + len(ls_["try"]) + 2 * len(ls_["check"]) for ls_ in p["lessons"])
        for p in data["paths"]
    )
    assert len(texts) == expected
    for text in texts:
        for lang in LANGUAGES:
            assert text[lang].strip(), text


def test_loader_keeps_every_shipped_lesson():
    loaded = load_learning_paths(_FILE, examples_dir=_EXAMPLES_ROOT)
    assert [len(p["lessons"]) for p in loaded] == [len(p["lessons"]) for p in _shipped()["paths"]]
    lesson = loaded[0]["lessons"][0]
    # Aliased keys come back as authored, not as Python attribute names.
    assert "try" in lesson and "try_" not in lesson
    assert "zh-TW" in lesson["title"]


# ── validation ────────────────────────────────────────────────────────────

def _minimal(**lesson_overrides) -> dict:
    t = {"en": "x", "zh-TW": "x"}
    lesson = {
        "id": "l1", "example": "A/B", "title": t,
        "objectives": [t, t], "try": [t, t], "check": [{"q": t, "a": t}],
    }
    lesson.update(lesson_overrides)
    return {"version": 1, "paths": [
        {"id": "p1", "level": "beginner", "title": t, "summary": t, "lessons": [lesson]},
    ]}


@pytest.mark.parametrize("override", [
    {"example": "../etc"},
    {"example": "/abs"},
    {"title": {"en": "only english"}},
    {"title": {"en": "x", "zh-TW": "  "}},
    {"objectives": [{"en": "x", "zh-TW": "x"}]},
    {"requires": ["curl | sh"]},
    {"id": "Bad Id"},
    {"surprise": 1},
])
def test_invalid_lessons_are_refused(override):
    with pytest.raises(Exception):
        parse_learning_paths(_minimal(**override))


def test_duplicate_lesson_ids_are_refused():
    data = _minimal()
    data["paths"].append({**data["paths"][0], "id": "p2"})
    with pytest.raises(Exception):
        parse_learning_paths(data)


# ── the route ─────────────────────────────────────────────────────────────

@pytest.fixture
def examples_root(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "examples"
    (root / "A" / "B").mkdir(parents=True)
    (root / "A" / "B" / "graph.json").write_text('{"nodes": [], "edges": []}', encoding="utf-8")
    monkeypatch.setattr(settings, "EXAMPLES_DIR", root)
    return root


async def test_route_serves_the_shipped_file(test_client):
    response = await test_client.get("/api/examples/learning-paths")
    assert response.status_code == 200
    body = response.json()
    assert [p["id"] for p in body] == [p["id"] for p in _shipped()["paths"]]


async def test_route_serves_a_valid_file(test_client, examples_root):
    (examples_root / "learning_paths.json").write_text(json.dumps(_minimal()), encoding="utf-8")
    response = await test_client.get("/api/examples/learning-paths")
    assert response.status_code == 200
    assert response.json()[0]["lessons"][0]["example"] == "A/B"


@pytest.mark.parametrize("content", ["{not json", '{"version": 1, "paths": "nope"}', "[]"])
async def test_broken_file_gives_empty_list_and_warning(test_client, examples_root, content, caplog):
    (examples_root / "learning_paths.json").write_text(content, encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="app.core.learning_paths"):
        response = await test_client.get("/api/examples/learning-paths")
    assert response.status_code == 200
    assert response.json() == []
    assert any("learning paths" in r.message for r in caplog.records)


async def test_missing_file_gives_empty_list(test_client, examples_root):
    response = await test_client.get("/api/examples/learning-paths")
    assert response.status_code == 200
    assert response.json() == []


async def test_lesson_with_missing_example_is_dropped(test_client, examples_root, caplog):
    data = _minimal()
    gone = {**data["paths"][0]["lessons"][0], "id": "l2", "example": "Gone/Away"}
    data["paths"][0]["lessons"].append(gone)
    (examples_root / "learning_paths.json").write_text(json.dumps(data), encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="app.core.learning_paths"):
        response = await test_client.get("/api/examples/learning-paths")
    assert [x["id"] for x in response.json()[0]["lessons"]] == ["l1"]
    assert any("missing example" in r.message for r in caplog.records)
