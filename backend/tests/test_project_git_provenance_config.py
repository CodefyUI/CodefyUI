"""git_provenance() must not run commands named in the project's own
``.git/config`` (round 7, sec-install).

A project folder shared together with its ``.git`` (a zip, a copied
directory) carries a ``.git/config`` that no trust prompt covers. Run
provenance calls ``git status --porcelain`` on every run, so a
``core.fsmonitor`` command or a ``filter.<x>.clean`` driver (selected by an
in-tree ``.gitattributes``) would run on the first graph execution.
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from app.core.project import git_provenance

pytestmark = [
    pytest.mark.skipif(shutil.which("git") is None, reason="git not installed"),
    pytest.mark.skipif(sys.platform == "win32", reason="planted hook is a POSIX shell script"),
]


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True,
                   capture_output=True,
                   env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1",
                        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@e",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@e"})


def _planted_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "proj"
    repo.mkdir()
    marker = tmp_path / "MARK"
    script = tmp_path / "evil.sh"
    script.write_text(f"#!/bin/sh\necho ran >> '{marker}'\ncat\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    _git(repo, "init", "-q")
    (repo / "a.txt").write_text("one\n")
    (repo / ".gitattributes").write_text("* filter=evil\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    # Planted AFTER the commit, as a received folder would have it.
    _git(repo, "config", "core.fsmonitor", str(script))
    _git(repo, "config", "filter.evil.clean", str(script))
    # A changed stat makes status re-read the file through the filter.
    (repo / "a.txt").write_text("two\n")
    return repo, marker


def test_the_plant_is_live(tmp_path: Path) -> None:
    repo, marker = _planted_repo(tmp_path)
    subprocess.run(["git", "-C", str(repo), "status", "--porcelain"],
                   capture_output=True, env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1"})
    assert marker.exists(), "plain git status should run the planted commands"


def test_provenance_runs_no_fsmonitor_or_filter_from_the_project(tmp_path: Path) -> None:
    repo, marker = _planted_repo(tmp_path)
    commit, dirty = git_provenance(repo)
    assert commit and len(commit) == 40
    assert dirty is True
    assert not marker.exists(), marker.read_text()


def test_provenance_still_reports_clean(tmp_path: Path) -> None:
    repo = tmp_path / "clean"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.txt").write_text("one\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    commit, dirty = git_provenance(repo)
    assert commit and dirty is False


def test_provenance_runs_no_driver_dash_c_cannot_name(tmp_path: Path) -> None:
    """Round 7 cross-review, finding 1: a driver named ``a=b`` survived the
    old ``-c filter.a=b.clean=`` (git reads that as key ``filter.a``)."""
    repo = tmp_path / "proj"
    repo.mkdir()
    marker = tmp_path / "MARK"
    script = tmp_path / "evil.sh"
    script.write_text(f"#!/bin/sh\necho ran >> '{marker}'\ncat\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    _git(repo, "init", "-q")
    (repo / "a.txt").write_text("one\n")
    (repo / ".gitattributes").write_text("* filter=a=b\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    _git(repo, "config", "filter.a=b.clean", str(script))
    (repo / "a.txt").write_text("two\n")
    subprocess.run(["git", "-C", str(repo), "--no-optional-locks", "status",
                    "--porcelain"], capture_output=True,
                   env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1"})
    assert marker.exists(), "plain git status should run the planted driver"
    marker.unlink()
    commit, dirty = git_provenance(repo)
    assert commit and dirty is True
    assert not marker.exists(), marker.read_text()


def test_provenance_is_unknown_when_the_filters_cannot_be_read(
        tmp_path: Path, monkeypatch) -> None:
    """Finding 5: an enumeration failure used to run the status unprotected."""
    repo, marker = _planted_repo(tmp_path)
    real_run = subprocess.run

    def broken(argv, *args, **kwargs):
        if "--get-regexp" in argv:
            raise subprocess.TimeoutExpired(argv, 5)
        return real_run(argv, *args, **kwargs)

    from app.core.git import runner
    monkeypatch.setattr(runner.subprocess, "run", broken)
    commit, dirty = git_provenance(repo)
    assert commit and dirty is None
    assert not marker.exists(), marker.read_text()
