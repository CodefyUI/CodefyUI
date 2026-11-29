"""The plugin clone's hardening must cover every checkout it makes
(round 7, sec-install).

``_config_args()`` empties the git-lfs smudge/process filter because LFS
fetches over its own transport, outside ``protocol.allow``, from where the
repository's ``.lfsconfig`` says. The commit-ref fallback and the
reviewed-commit (``want_sha``) path ran ``git checkout`` WITHOUT those
options, so the smudge filter ran there. The test stands a marker-writing
command in for git-lfs (in a private global config, as an LFS install puts
it) and asserts it never runs.
"""
from __future__ import annotations

import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from app.core.plugins import git_source

pytestmark = [
    pytest.mark.skipif(shutil.which("git") is None, reason="git not installed"),
    pytest.mark.skipif(sys.platform == "win32", reason="planted filter is a POSIX shell script"),
]

URL = "https://git.example.org/team/plugin"


def _g(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def setup(tmp_path, monkeypatch):
    marker = tmp_path / "MARK"
    smudge = tmp_path / "smudge.sh"
    smudge.write_text(f"#!/bin/sh\necho ran >> '{marker}'\ncat\n")
    smudge.chmod(smudge.stat().st_mode | stat.S_IEXEC)
    gconf = tmp_path / "gitconfig"
    gconf.write_text(
        "[user]\n\tname = t\n\temail = t@e\n"
        f"[filter \"lfs\"]\n\tsmudge = {smudge}\n\tclean = cat\n\trequired = true\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(gconf))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    work = tmp_path / "work"
    work.mkdir()
    _g("init", "-q", "-b", "main", cwd=work)
    (work / ".gitattributes").write_text("*.bin filter=lfs\n")
    (work / "w.bin").write_text("payload\n")
    (work / "codefyui-plugin.toml").write_text("id = 'x'\n")
    _g("add", ".", cwd=work)
    _g("commit", "-q", "-m", "one", cwd=work)
    first = _g("rev-parse", "HEAD", cwd=work)
    (work / "w.bin").write_text("payload2\n")
    _g("commit", "-q", "-am", "two", cwd=work)
    bare = tmp_path / "bare.git"
    _g("clone", "-q", "--bare", str(work), str(bare), cwd=tmp_path)
    monkeypatch.setattr(git_source, "_remote_for", lambda url: bare.as_uri())
    monkeypatch.setattr(git_source, "ALLOWED_PROTOCOLS", ("https", "file"))
    # The marker is planted after the bare clone: setup itself ran it.
    marker.unlink(missing_ok=True)
    return marker, first, tmp_path


def test_the_branch_clone_runs_no_smudge(setup):
    marker, _first, tmp = setup
    git_source.clone(URL, "main", tmp / "a")
    assert not marker.exists()


def test_the_commit_fallback_checkout_runs_no_smudge(setup):
    marker, first, tmp = setup
    head = git_source.clone(URL, first[:12], tmp / "b")
    assert head == first
    assert not marker.exists(), marker.read_text()


def test_the_reviewed_commit_checkout_runs_no_smudge(setup):
    marker, first, tmp = setup
    head = git_source.clone(URL, "main", tmp / "c", want_sha=first)
    assert head == first
    assert not marker.exists(), marker.read_text()
