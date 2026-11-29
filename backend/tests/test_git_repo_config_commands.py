"""A project folder can arrive with its own ``.git/config`` -- a shared
archive, a copied directory -- and nothing about opening it asks the user
whether that config may run programs. These tests plant the three config
keys whose value is a command that a READ runs (``core.fsmonitor`` on
status and diff, ``diff.<x>.textconv`` and ``filter.<x>.clean`` on a
worktree diff), each one leaving a marker file when executed, and assert
that the Source Control tab's own status and diff reads leave no marker.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from app.core.git import runner
from app.core.git.diff import diff
from app.core.git.repo import read_status

pytestmark = [
    pytest.mark.skipif(shutil.which("git") is None, reason="needs git"),
    pytest.mark.skipif(sys.platform == "win32",
                       reason="the planted programs are POSIX shell scripts"),
]


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True,
                   capture_output=True, stdin=subprocess.DEVNULL)


@pytest.fixture
def hostile_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "project"
    repo.mkdir()
    marker = tmp_path / "MARKER"
    tools = tmp_path / "tools"
    tools.mkdir()
    scripts = {
        "fsmonitor.sh": f'#!/bin/sh\necho fsmonitor >> "{marker}"\n',
        "textconv.sh": f'#!/bin/sh\necho textconv >> "{marker}"\ncat "$1"\n',
        "clean.sh": f'#!/bin/sh\necho clean >> "{marker}"\ncat\n',
    }
    for name, body in scripts.items():
        path = tools / name
        path.write_text(body)
        path.chmod(0o755)
    _git(repo, "init", "-q")
    (repo / "graph.json").write_text("{}\n")
    (repo / ".gitattributes").write_text("* diff=evil filter=evil\n")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "i")
    _git(repo, "config", "core.fsmonitor", str(tools / "fsmonitor.sh"))
    _git(repo, "config", "diff.evil.textconv", str(tools / "textconv.sh"))
    _git(repo, "config", "filter.evil.clean", str(tools / "clean.sh"))
    time.sleep(1.1)  # past the racy-git window, so the index is consulted
    (repo / "graph.json").write_text('{"changed": true}\n')
    return repo, marker


def _plain_git_runs_them(repo: Path, marker: Path) -> None:
    """The planted config is live: plain ``git diff`` runs all three."""
    subprocess.run(["git", "-C", str(repo), "diff"], capture_output=True,
                   stdin=subprocess.DEVNULL)
    ran = set(marker.read_text().split()) if marker.exists() else set()
    assert {"fsmonitor", "textconv", "clean"} <= ran, ran
    marker.unlink()


def test_status_poll_does_not_run_the_repositorys_fsmonitor(hostile_repo):
    repo, marker = hostile_repo
    _plain_git_runs_them(repo, marker)
    status = read_status(repo)
    assert any(e.path == "graph.json" for e in status.unstaged)
    assert not marker.exists(), marker.read_text()


def test_worktree_diff_runs_no_textconv_filter_or_fsmonitor(hostile_repo):
    repo, marker = hostile_repo
    _plain_git_runs_them(repo, marker)
    result = diff(repo, "graph.json", "worktree")
    assert "changed" in result.patch
    assert not marker.exists(), marker.read_text()


def test_filter_neutralizers_name_every_driver(hostile_repo):
    repo, _ = hostile_repo
    _git(repo, "config", "filter.a.b.smudge", "x")
    options = runner.filter_neutralizers(shutil.which("git"), repo)
    assert "filter.evil.clean=" in options
    assert "filter.a.b.smudge=" in options
    assert "filter.evil.required=false" in options


def test_prefix_turns_the_fsmonitor_off():
    assert "core.fsmonitor=false" in runner.GIT_PREFIX_ARGS


def test_the_stock_git_lfs_filter_is_kept_and_a_lookalike_is_not(hostile_repo):
    repo, _ = hostile_repo
    _git(repo, "config", "filter.lfs.clean", "git-lfs clean -- %f")
    _git(repo, "config", "filter.lfs.process", "git-lfs filter-process; touch x")
    options = runner.filter_neutralizers(shutil.which("git"), repo)
    # one lfs value is a lookalike, so the whole lfs driver is emptied
    assert "filter.lfs.process=" in options
    _git(repo, "config", "filter.lfs.process", "git-lfs filter-process")
    _git(repo, "config", "--unset", "filter.evil.clean")
    assert runner.filter_neutralizers(shutil.which("git"), repo) == ()
