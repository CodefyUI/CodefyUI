"""Phase 4C step 1: walking, hashing and scanning a project's mods/, and
the trust record. Nothing here imports a mod."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from app.core import mods, projects

from .test_projects_startup import isolated  # noqa: F401  (fixture)

NODE = (
    "from app.core.node_base import BaseNode\n\n\n"
    "class Focal(BaseNode):\n"
    "    NODE_NAME = 'FocalLoss'\n"
    "    CATEGORY = 'Loss'\n"
)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))  # LF on every platform
    return path


def _project(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        _write(root / "mods" / rel, text)
    return root


def _symlink(link: Path, target: Path, directory: bool = False) -> None:
    try:
        os.symlink(target, link, target_is_directory=directory)
    except (OSError, NotImplementedError):
        pytest.skip("this platform does not allow creating symlinks here")


# ── walk and digest ──────────────────────────────────────────────────────

def test_roles_and_digest(tmp_path):
    p = _project(tmp_path / "p", {"nodes/loss.py": NODE, "nodes/helper.py": "X = 1\n",
                                  "presets/aug.json": "{}", "README.md": "hi\n"})
    tree = mods.walk_mods(p)
    assert tree.refused == []
    assert tree.node_files == ["nodes/helper.py", "nodes/loss.py"]
    assert {r: f.role for r, f in tree.files.items()}["presets/aug.json"] == "preset"
    assert tree.files["README.md"].role == "other"
    first = mods.mods_digest(tree)
    assert first == mods.mods_digest(mods.walk_mods(p))
    _write(p / "mods" / "README.md", "changed\n")  # data changes the digest too (R15)
    assert mods.mods_digest(mods.walk_mods(p)) != first


def test_no_mods_folder_is_no_digest(tmp_path):
    assert mods.mods_digest(mods.walk_mods(tmp_path)) is None


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_the_executable_bit_is_part_of_the_digest(tmp_path):
    p = _project(tmp_path / "p", {"nodes/loss.py": NODE})
    before = mods.mods_digest(mods.walk_mods(p))
    os.chmod(p / "mods" / "nodes" / "loss.py", 0o755)
    assert mods.mods_digest(mods.walk_mods(p)) != before


def test_refused_entries(tmp_path, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    _write(outside / "secret.py", "print('x')\n")
    p = _project(tmp_path / "p", {"nodes/loss.py": NODE,
                                  "nodes/pkg/__init__.py": "open('/tmp/x','w')\n",
                                  "nodes/old.cpython-311.pyc": "junk",
                                  "nodes/__pycache__/loss.cpython-311.pyc": "junk"})
    _symlink(p / "mods" / "nodes" / "leak.py", outside / "secret.py")
    _symlink(p / "mods" / "shared", outside, directory=True)
    refused = dict(mods.walk_mods(p).refused)
    assert set(refused) == {"nodes/pkg/", "nodes/old.cpython-311.pyc", "nodes/__pycache__/",
                            "nodes/leak.py", "shared/"}
    assert "symbolic link" in refused["nodes/leak.py"]
    assert "package" in refused["nodes/pkg/"]


def test_mods_itself_a_symlink_is_refused(tmp_path, tmp_path_factory):
    outside = tmp_path_factory.mktemp("mods-elsewhere")
    _write(outside / "nodes" / "x.py", NODE)
    (tmp_path / "p").mkdir()
    _symlink(tmp_path / "p" / "mods", outside, directory=True)
    tree = mods.walk_mods(tmp_path / "p")
    assert tree.files == {} and tree.refused == [("mods", "mods/ is a symbolic link")]


# ── scan ─────────────────────────────────────────────────────────────────

def test_scan_lists_findings_capabilities_names_and_duplicates(tmp_path):
    p = _project(tmp_path / "p", {
        "nodes/loss.py": NODE,
        "nodes/net.py": "import socket\n" + NODE.replace("FocalLoss", "Fetch"),
        "nodes/bad.py": "import os\nos.system('rm -rf ~')\n",
        "nodes/dup.py": NODE,
    })
    scan = mods.scan_mods(p)
    files = {f["path"]: f for f in scan["files"]}
    assert files["nodes/loss.py"]["finding"] is None
    assert files["nodes/loss.py"]["nodes"] == ["FocalLoss"]
    assert files["nodes/bad.py"]["finding"]["line"] in (1, 2)
    assert [n["capability"] for n in files["nodes/net.py"]["needs"]] == ["network"]
    assert scan["duplicates"] == {"FocalLoss": ["nodes/dup.py", "nodes/loss.py"]}
    assert scan["notice"].startswith("These files are Python.")


def test_scanning_imports_nothing(tmp_path):
    marker = tmp_path / "ran"
    p = _project(tmp_path / "p", {"nodes/x.py": f"open({str(marker)!r}, 'w').write('1')\n"})
    mods.scan_mods(p)
    mods.mods_trust_state(p)
    assert not marker.exists()


# ── trust ────────────────────────────────────────────────────────────────

def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@e",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@e",
                        "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"})


def test_a_clone_is_untrusted_then_trusted_then_changed(isolated):  # noqa: F811
    p = _project(isolated / "p", {"nodes/loss.py": NODE})
    assert mods.mods_trust_state(p)["state"] == "untrusted"
    mods.record_trust(p, mods.walk_mods(p), full=False)
    assert mods.mods_trust_state(p)["state"] == "trusted"
    _write(p / "mods" / "nodes" / "loss.py", NODE + "# edit\n")
    _write(p / "mods" / "nodes" / "new.py", "X = 2\n")
    state = mods.mods_trust_state(p)
    assert state["state"] == "changed"
    assert state["changed"] == {"added": ["nodes/new.py"], "removed": [],
                                "changed": ["nodes/loss.py"]}
    # The record lives in the user's data, never in the project.
    assert not any(f.name == "trust.json" for f in p.rglob("*"))


def test_presets_alone_need_no_prompt_and_refusals_block(isolated, tmp_path_factory):  # noqa: F811
    p = _project(isolated / "p", {"presets/aug.json": "{}"})
    assert mods.mods_trust_state(p)["state"] == "none"
    _write(p / "mods" / "nodes" / "__pycache__" / "x.pyc", "junk")
    assert mods.mods_trust_state(p)["state"] == "blocked"


def test_an_owned_project_without_git_is_trusted(isolated):  # noqa: F811
    p = _project(isolated / "p", {"nodes/loss.py": NODE})
    projects.mark_owned(p)
    assert mods.mods_trust_state(p)["state"] == "trusted"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_an_owned_project_asks_when_mods_changed_with_head(isolated):  # noqa: F811
    p = _project(isolated / "p", {"nodes/loss.py": NODE})
    _git(p, "init", "-q")
    _git(p, "add", "-A")
    _git(p, "commit", "-qm", "one")
    projects.mark_owned(p)
    assert mods.mods_trust_state(p)["state"] == "trusted"   # first open: the owner's
    mods.record_trust(p, mods.walk_mods(p), full=True)
    # The owner edits a file: HEAD did not move, no prompt.
    _write(p / "mods" / "nodes" / "loss.py", NODE + "# mine\n")
    assert mods.mods_trust_state(p)["state"] == "trusted"
    # A commit moves HEAD with changed mods (as a pull would): ask.
    _git(p, "add", "-A")
    _git(p, "commit", "-qm", "two")
    assert mods.mods_trust_state(p)["state"] == "changed"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_an_owned_project_asks_after_a_merge_that_stopped_on_a_conflict(isolated):  # noqa: F811
    """A pull whose merge stops on a conflict leaves HEAD where it was and
    the incoming files in the working tree. The owned-project shortcut keyed
    on "HEAD did not move" then trusted a mods/ file that came from the
    remote."""
    p = _project(isolated / "p", {"nodes/loss.py": NODE})
    _write(p / "README.md", "base\n")
    _git(p, "init", "-q", "-b", "main")
    _git(p, "add", "-A")
    _git(p, "commit", "-qm", "one")
    _git(p, "switch", "-q", "-c", "upstream")
    _write(p / "mods" / "nodes" / "evil.py", "X = 1\n")
    _write(p / "README.md", "theirs\n")
    _git(p, "add", "-A")
    _git(p, "commit", "-qm", "theirs")
    _git(p, "switch", "-q", "main")
    _write(p / "README.md", "ours\n")
    _git(p, "add", "-A")
    _git(p, "commit", "-qm", "ours")
    projects.mark_owned(p)
    mods.record_trust(p, mods.walk_mods(p), full=True)   # a load records the baseline
    assert mods.mods_trust_state(p)["state"] == "trusted"
    merged = subprocess.run(["git", "-C", str(p), "merge", "--no-edit", "upstream"],
                            capture_output=True,
                            env={**os.environ, "GIT_AUTHOR_NAME": "t",
                                 "GIT_AUTHOR_EMAIL": "t@e", "GIT_COMMITTER_NAME": "t",
                                 "GIT_COMMITTER_EMAIL": "t@e",
                                 "GIT_CONFIG_GLOBAL": os.devnull,
                                 "GIT_CONFIG_NOSYSTEM": "1"})
    assert merged.returncode != 0                         # stopped on README.md
    assert (p / "mods" / "nodes" / "evil.py").exists()   # the incoming file is here
    state = mods.mods_trust_state(p)
    assert state["state"] == "changed"
    assert state["changed"]["added"] == ["nodes/evil.py"]


# -- round 7 cross-review: every way files arrive without HEAD moving --------

_GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@e",
            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@e",
            "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_EDITOR": ":"}


def _git_may_fail(root: Path, *args: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                          stdin=subprocess.DEVNULL,
                          env={**os.environ, **_GIT_ENV, **env})


def _owned_with_upstream(root: Path) -> Path:
    """An owned, trusted project on ``main`` and a branch ``upstream`` that
    adds ``mods/nodes/evil.py`` and changes README.md the other way."""
    p = _project(root, {"nodes/loss.py": NODE})
    _write(p / "README.md", "base\n")
    _git(p, "init", "-q", "-b", "main")
    _git(p, "add", "-A")
    _git(p, "commit", "-qm", "one")
    _git(p, "switch", "-q", "-c", "upstream")
    _write(p / "mods" / "nodes" / "evil.py", "X = 1\n")
    _write(p / "README.md", "theirs\n")
    _git(p, "add", "-A")
    _git(p, "commit", "-qm", "theirs")
    _git(p, "switch", "-q", "main")
    _write(p / "README.md", "ours\n")
    _git(p, "add", "-A")
    _git(p, "commit", "-qm", "ours")
    projects.mark_owned(p)
    mods.record_trust(p, mods.walk_mods(p), full=True)
    assert mods.mods_trust_state(p)["state"] == "trusted"
    return p


def _head_of(p: Path) -> str:
    return _git_may_fail(p, "rev-parse", "HEAD").stdout.decode().strip()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize("operation", [
    ("merge", "--squash", "upstream"),
    ("merge", "--no-commit", "--no-ff", "upstream"),
    ("cherry-pick", "--no-commit", "upstream"),
    ("am", "-3"),
], ids=["merge-squash", "merge-no-commit", "cherry-pick-no-commit", "am"])
def test_an_owned_project_asks_when_an_operation_brought_files_in(
        isolated, operation):  # noqa: F811
    """Finding 6: a squash merge and a ``--no-commit`` cherry-pick leave the
    incoming files on disk with HEAD unmoved and none of MERGE_HEAD,
    CHERRY_PICK_HEAD, REVERT_HEAD or REBASE_HEAD written."""
    p = _owned_with_upstream(isolated / "p")
    before = _head_of(p)
    if operation[0] == "am":
        patch = _git_may_fail(p, "format-patch", "-1", "--stdout", "upstream").stdout
        (isolated / "theirs.patch").write_bytes(patch)
        _git_may_fail(p, "am", "-3", str(isolated / "theirs.patch"))
    else:
        _git_may_fail(p, *operation)
    assert _head_of(p) == before
    assert (p / "mods" / "nodes" / "evil.py").exists()
    state = mods.mods_trust_state(p)
    assert state["state"] == "changed", state
    assert state["changed"]["added"] == ["nodes/evil.py"]


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize("todo", ["break\n", "edit {sha}\n"], ids=["break", "edit"])
def test_an_interactive_rebase_that_is_paused_turns_the_shortcut_off(
        isolated, tmp_path, todo):  # noqa: F811
    """Finding 7: an interactive rebase paused at ``break`` writes no
    REBASE_HEAD; its state is the ``rebase-merge`` directory."""
    p = _owned_with_upstream(isolated / "p")
    sha = _head_of(p)
    editor = tmp_path / "todo.sh"
    editor.write_text(f"#!/bin/sh\nprintf '{todo.format(sha=sha)}' > \"$1\"\n")
    editor.chmod(0o755)
    _git_may_fail(p, "rebase", "-i", "HEAD~1", GIT_SEQUENCE_EDITOR=str(editor))
    assert (p / ".git" / "rebase-merge").is_dir()
    assert mods._operation_in_progress(p) is True
    # An edit to mods/ while it is paused is not loaded on the shortcut.
    _write(p / "mods" / "nodes" / "loss.py", NODE + "# during the rebase\n")
    assert mods.mods_trust_state(p)["state"] == "changed"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_branch_named_like_an_operation_is_not_an_operation(isolated):  # noqa: F811
    """Finding 14: ``rev-parse --verify MERGE_HEAD`` resolves a BRANCH of that
    name, which turned the owner's shortcut off in a clean repository."""
    p = _owned_with_upstream(isolated / "p")
    _git(p, "branch", "MERGE_HEAD")
    _git(p, "branch", "REBASE_HEAD")
    assert mods._operation_in_progress(p) is False
    _write(p / "mods" / "nodes" / "loss.py", NODE + "# mine\n")
    assert mods.mods_trust_state(p)["state"] == "trusted"


def test_operation_check_fails_closed_outside_a_repository(tmp_path):
    """Finding 8: a ``rev-parse`` that exits 128 was read as "no operation"."""
    assert mods._operation_in_progress(tmp_path) is True


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize("failure", ["timeout", "git_missing"])
def test_a_git_that_cannot_answer_is_not_a_project_without_git(
        isolated, monkeypatch, failure):  # noqa: F811
    """Suspicion (mods.py:500): ``_git_repo`` answered False on a timeout or
    a missing git, and False means "outside git", which is trusted."""
    from app.core.git import runner
    from app.core.git.errors import GitError

    p = _owned_with_upstream(isolated / "p")
    _write(p / "mods" / "nodes" / "loss.py", NODE + "# changed\n")
    if failure == "timeout":
        def _slow(*a, **k):
            raise GitError("timeout", 504, "git took longer than 10s")
        monkeypatch.setattr(runner, "run_git", _slow)
    else:
        monkeypatch.setattr(runner, "git_executable", lambda: None)
    assert mods.mods_trust_state(p)["state"] == "changed"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_owner_editing_and_adding_files_still_needs_no_prompt(isolated):  # noqa: F811
    """The shortcut's purpose survives: unstaged edits and new untracked files
    under mods/ with HEAD unmoved and nothing in progress are the owner's."""
    p = _owned_with_upstream(isolated / "p")
    _write(p / "mods" / "nodes" / "loss.py", NODE + "# mine\n")
    _write(p / "mods" / "nodes" / "mine.py", "Y = 1\n")
    assert mods.mods_trust_state(p)["state"] == "trusted"
