"""The `author-project-node` skill's example is a node that loads (round 6, H6).

An agent copies the skill's code. If it ever stops loading through the mods
loader, or stops computing what it says, this test fails before a model is
taught a broken recipe.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

from app.core import mods
from app.core.node_registry import registry
from app.core.project import scaffold_project

from .test_projects_startup import isolated  # noqa: F401  (fixture)

_SKILL = Path(__file__).resolve().parents[2] / "skills" / "author-project-node" / "SKILL.md"


@pytest.fixture(autouse=True)
def _unloaded(monkeypatch):
    monkeypatch.setattr(mods, "_ran", set())
    mods.unload_project_mods()
    yield
    mods.unload_project_mods()


def _example() -> str:
    blocks = re.findall(r"```python\n(.*?)```", _SKILL.read_text(encoding="utf-8"), re.S)
    assert blocks, "the skill has no python example"
    return blocks[0]


def test_the_example_loads_as_a_project_node_and_runs(isolated):  # noqa: F811
    root = isolated / "p"
    scaffold_project(root)
    node_file = root / "mods" / "nodes" / "clip_norm.py"
    node_file.parent.mkdir(parents=True)
    node_file.write_bytes(_example().encode("utf-8"))
    root = root.resolve()
    tree = mods.walk_mods(root)
    scan = mods.scan_mods(root, tree)
    assert scan["files"][0]["nodes"] == ["ClipNorm"]
    assert scan["files"][0]["finding"] is None
    mods.record_trust(root, tree, full=False)
    status = mods.load_project_mods(root)
    assert status["nodes"] == ["project:ClipNorm"]

    cls = registry.get("project:ClipNorm")
    assert len(cls.DESCRIPTION) <= 56
    out = cls().execute({"tensor": torch.tensor([[3.0, 4.0], [0.3, 0.4]])}, {"max_norm": 1.0})
    assert torch.allclose(out["tensor"], torch.tensor([[0.6, 0.8], [0.3, 0.4]]))


def test_the_skill_names_the_prompt_and_the_reload():
    text = _SKILL.read_text(encoding="utf-8")
    for phrase in ("project:<NODE_NAME>", "Reload Nodes", "Trust these files completely",
                   "mods/nodes/", "not available yet"):
        assert phrase in text


def test_the_skill_does_not_ask_for_full_trust_by_default():
    # Round 6, round 3: the model told every user to tick "Trust these files
    # completely", which is needed only for a file the scan had a finding for.
    text = " ".join(_SKILL.read_text(encoding="utf-8").split())
    assert "Do not tell them to tick **Trust these files completely**" in text
    assert "needed only when the prompt lists a finding for your file" in text
    assert "Say which finding you expect" in text


def test_the_expected_findings_are_what_the_scan_says():
    """Every row of the skill's finding table is the scan's own verdict, and
    every library it calls finding-free gives none."""
    import re

    from app.core.mods import scan_file

    text = _SKILL.read_text(encoding="utf-8")
    rows = re.findall(r"^\s*\| `([^`]+)`[^|]*\| ([^|]+?) \|$", text, re.M)
    assert len(rows) >= 5
    for code, says in rows:
        source = code.replace("(...)", "('1')") + "\n"
        finding = scan_file("mods/nodes/x.py", source.encode())["finding"]
        assert finding is not None, code
        assert finding["message"].startswith("line 1: " + says), (code, finding["message"])
    free = re.search(r"^\s*(`numpy`.*?) give no\s*$", text, re.M | re.S).group(1)
    for lib in re.findall(r"`([^`]+)`", free):
        source = "x = open('a')\n" if lib == "open()" else f"import {lib}\n"
        assert scan_file("mods/nodes/x.py", source.encode())["finding"] is None, lib
