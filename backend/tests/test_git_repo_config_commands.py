"""A project folder can arrive with its own ``.git/config`` -- a shared
archive, a copied directory -- and nothing about opening it asks the user
whether that config may run programs. These tests plant the three config
keys whose value is a command that a READ runs (``core.fsmonitor`` on
status and diff, ``diff.<x>.textconv`` and ``filter.<x>.clean`` on a
worktree diff), each one leaving a marker file when executed, and assert
that the Source Control tab's own status and diff reads leave no marker.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from app.core.git import runner
from app.core.git.diff import diff
from app.core.git.errors import GitError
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
    assert ("filter.evil.clean", "") in options
    assert ("filter.a.b.smudge", "") in options
    assert ("filter.evil.required", "false") in options


def test_prefix_turns_the_fsmonitor_off():
    assert "core.fsmonitor=false" in runner.GIT_PREFIX_ARGS


def test_the_stock_git_lfs_filter_is_kept_and_a_lookalike_is_not(hostile_repo):
    repo, _ = hostile_repo
    _git(repo, "config", "filter.lfs.clean", "git-lfs clean -- %f")
    _git(repo, "config", "filter.lfs.process", "git-lfs filter-process; touch x")
    options = runner.filter_neutralizers(shutil.which("git"), repo)
    # one lfs value is a lookalike, so the whole lfs driver is emptied
    assert ("filter.lfs.process", "") in options
    _git(repo, "config", "filter.lfs.process", "git-lfs filter-process")
    _git(repo, "config", "--unset", "filter.evil.clean")
    assert runner.filter_neutralizers(shutil.which("git"), repo) == ()


# --- round 7 cross-review: drivers -c cannot name, submodules, lazy fetch ---


def _tool(tmp_path: Path, marker: Path, name: str, body: str) -> Path:
    tools = tmp_path / "tools"
    tools.mkdir(exist_ok=True)
    path = tools / name
    path.write_text(f'#!/bin/sh\necho {name} >> "{marker}"\n{body}\n')
    path.chmod(0o755)
    return path


def _commit_all(repo: Path, message: str = "c") -> None:
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t",
         "-c", "core.fsmonitor=false", "commit", "-qm", message)


def _head(repo: Path) -> str:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True,
                          stdin=subprocess.DEVNULL).stdout.strip()


def _every_read(repo: Path, path: str) -> None:
    """The four reads the tab makes: status, worktree, cached, commit diff."""
    read_status(repo)
    diff(repo, path, "worktree")
    diff(repo, path, "index")
    diff(repo, path, "commit", sha=_head(repo))


def _filter_repo(tmp_path: Path, driver: str) -> tuple[Path, Path]:
    """A repository whose ``graph.json`` goes through filter *driver*,
    defined in ``.git/config`` with a clean command that leaves a marker."""
    repo = tmp_path / "project"
    repo.mkdir()
    marker = tmp_path / "MARKER"
    clean = _tool(tmp_path, marker, "clean.sh", "cat")
    _git(repo, "init", "-q")
    (repo / "graph.json").write_text("{}\n")
    (repo / ".gitattributes").write_text(f"graph.json filter={driver}\n")
    _commit_all(repo)
    with (repo / ".git" / "config").open("a") as config:
        config.write(f'[filter "{driver}"]\n\tclean = {clean}\n')
    time.sleep(1.1)  # past the racy-git window
    # Same bytes, new mtime: status has to hash the file, through the filter.
    (repo / "graph.json").write_text("{}\n")
    return repo, marker


@pytest.mark.parametrize("driver", ["a=b", ""], ids=["equals-sign", "empty"])
def test_a_driver_name_that_dash_c_cannot_name_runs_nothing(tmp_path, driver):
    """Findings 1 and 2: ``-c filter.a=b.clean=`` sets ``filter.a``, and the
    old enumeration skipped the empty name; both drivers ran on a read."""
    repo, marker = _filter_repo(tmp_path, driver)
    # --no-optional-locks: a plain status would otherwise refresh the index,
    # and the reads below would then have nothing to hash.
    subprocess.run(["git", "-C", str(repo), "--no-optional-locks", "status",
                    "--porcelain"], capture_output=True, stdin=subprocess.DEVNULL)
    assert marker.exists(), "the planted driver is live for plain git"
    marker.unlink()

    _every_read(repo, "graph.json")
    assert not marker.exists(), marker.read_text()


def test_a_submodules_filter_does_not_run_on_the_parents_reads(tmp_path):
    """Finding 3: status and diff walk into a submodule's working tree under
    the submodule's own config, which the parent's enumeration never sees."""
    marker = tmp_path / "MARKER"
    clean = _tool(tmp_path, marker, "clean.sh", "cat")
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q")
    (origin / "data.txt").write_text("one\n")
    (origin / ".gitattributes").write_text("* filter=evil\n")
    _commit_all(origin)
    repo = tmp_path / "project"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "graph.json").write_text("{}\n")
    _commit_all(repo)
    _git(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q",
         str(origin), "sub")
    _commit_all(repo, "sub")
    _git(repo / "sub", "config", "filter.evil.clean", str(clean))
    time.sleep(1.1)
    (repo / "sub" / "data.txt").write_text("two\n")
    (repo / "graph.json").write_text('{"changed": true}\n')
    subprocess.run(["git", "-C", str(repo), "--no-optional-locks", "status",
                    "--porcelain"], capture_output=True, stdin=subprocess.DEVNULL,
                   env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    assert marker.exists(), "the submodule's driver is live for plain git"
    marker.unlink()

    _every_read(repo, "graph.json")
    assert not marker.exists(), marker.read_text()


def test_a_partial_clone_does_not_fetch_during_a_read(tmp_path):
    """Finding 4: a missing blob makes a diff fetch it, through a transport
    the repository's config names (here ``remote.origin.uploadpack``)."""
    marker = tmp_path / "MARKER"
    pack = _tool(tmp_path, marker, "upload-pack.sh", 'exec git-upload-pack "$@"')
    server = tmp_path / "server"
    server.mkdir()
    _git(server, "init", "-q")
    _git(server, "config", "uploadpack.allowFilter", "true")
    (server / "graph.json").write_text("{}\n")
    _commit_all(server)
    (server / "graph.json").write_text('{"changed": true}\n')
    _commit_all(server)
    repo = tmp_path / "project"
    _git(tmp_path, "clone", "-q", "--no-checkout", "--filter=blob:none",
         server.as_uri(), str(repo))
    _git(repo, "config", "remote.origin.uploadpack", str(pack))

    for scope, sha in (("index", None), ("commit", _head(repo))):
        try:
            diff(repo, "graph.json", scope, sha=sha)
        except GitError as exc:
            # The object is not here; saying so is the right answer.
            assert exc.code != "invalid_path", exc.message
    read_status(repo)
    assert not marker.exists(), marker.read_text()

    # Checked LAST: plain git fetches the blobs, after which there would be
    # nothing left for the reads above to fetch.
    plain = subprocess.run(["git", "-C", str(repo), "diff-tree", "-p", "HEAD"],
                           capture_output=True, stdin=subprocess.DEVNULL)
    assert marker.exists(), plain.stderr


class _Proc:
    def __init__(self, returncode: int, stdout: bytes = b""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, b"boom"


@pytest.mark.parametrize("failure", ["timeout", "oserror", "exit-2"])
def test_a_filter_list_that_cannot_be_read_refuses_the_read(
        hostile_repo, monkeypatch, failure):
    """Finding 5: the enumeration used to fail OPEN -- no overrides, and the
    status ran the planted clean filter."""
    repo, marker = hostile_repo
    real_run = subprocess.run

    def broken(argv, *args, **kwargs):
        if "--get-regexp" not in argv:
            return real_run(argv, *args, **kwargs)
        if failure == "timeout":
            raise subprocess.TimeoutExpired(argv, 5)
        if failure == "oserror":
            raise OSError("cannot start")
        return _Proc(2)

    monkeypatch.setattr(runner.subprocess, "run", broken)
    with pytest.raises(GitError) as caught:
        read_status(repo)
    assert caught.value.code == "git_failed"
    assert caught.value.hint and "nothing was run" in caught.value.hint
    with pytest.raises(GitError):
        diff(repo, "graph.json", "worktree")
    assert not marker.exists(), marker.read_text()


def test_a_repository_with_no_filters_reads_normally(tmp_path, monkeypatch):
    """``config --get-regexp`` exits 1 for "no match"; that is not a failure."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "empty-global"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = tmp_path / "project"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "graph.json").write_text("{}\n")
    _commit_all(repo)
    assert runner.filter_neutralizers(shutil.which("git"), repo) == ()
    (repo / "graph.json").write_text('{"a": 1}\n')
    assert any(e.path == "graph.json" for e in read_status(repo).unstaged)


def test_an_old_git_refuses_a_driver_it_cannot_be_told_about(
        tmp_path, monkeypatch):
    """Before git 2.31 there is no ``GIT_CONFIG_KEY_<n>``; a key with ``=``
    in it cannot be passed, so the read is refused rather than run."""
    repo, marker = _filter_repo(tmp_path, "a=b")
    monkeypatch.setattr(runner, "git_version", lambda: (2, 30, 0))
    with pytest.raises(GitError) as caught:
        read_status(repo)
    assert "'='" in caught.value.message
    assert not marker.exists()


@pytest.mark.skipif(subprocess.run(["git", "lfs", "version"], capture_output=True,
                                   stdin=subprocess.DEVNULL).returncode != 0,
                    reason="needs git-lfs")
def test_an_lfs_extension_takes_the_stock_lfs_filter_off_the_exempt_list(
        tmp_path, monkeypatch):
    """Suspicion (runner.py:615): the exempt ``git-lfs clean`` runs every
    ``lfs.extension.<x>.clean`` command the repository's config names."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "global"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    marker = tmp_path / "MARKER"
    ext = _tool(tmp_path, marker, "ext.sh", "cat")
    repo = tmp_path / "project"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "filter.lfs.clean", "git-lfs clean -- %f")
    _git(repo, "config", "filter.lfs.smudge", "git-lfs smudge -- %f")
    _git(repo, "config", "filter.lfs.process", "git-lfs filter-process")
    _git(repo, "config", "filter.lfs.required", "true")
    (repo / ".gitattributes").write_text("*.bin filter=lfs -text\n")
    (repo / "a.bin").write_text("hello\n")
    _commit_all(repo)
    _git(repo, "config", "lfs.extension.evil.clean", f"{ext} %f")
    _git(repo, "config", "lfs.extension.evil.smudge", "cat")
    _git(repo, "config", "lfs.extension.evil.priority", "0")
    time.sleep(1.1)
    (repo / "a.bin").write_text("hello\n")
    subprocess.run(["git", "-C", str(repo), "--no-optional-locks", "status"],
                   capture_output=True, stdin=subprocess.DEVNULL)
    assert marker.exists(), "git-lfs runs the extension for plain git"
    marker.unlink()

    options = runner.filter_neutralizers(shutil.which("git"), repo)
    assert ("filter.lfs.clean", "") in options
    read_status(repo)
    diff(repo, "a.bin", "worktree")
    assert not marker.exists(), marker.read_text()
