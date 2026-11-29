"""A name that reaches an entry its folder does not list is refused
(round 7, sec-files).

On Windows a volume with 8.3 names on (the system drive, by default) gives
every long name a short alias: ``.git`` is reachable as ``GIT~1``, ``.env``
as ``ENV~1``, ``credentials.json`` as ``CREDEN~1.JSO``. ``os.listdir`` lists
only the long name, so the read rules, which look at the spelling, saw
``GIT~1/config`` as an ordinary path and read the repository config.

macOS and Linux have no such aliases, so the test makes one: a real
directory ``GIT~1`` holds the file, and the folder listing ``locate`` asks
for shows it under its long name ``.git``, which is what Windows does.
"""

import os

import pytest

from app.core import agent_files


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "GIT~1").mkdir()
    (root / "GIT~1" / "config").write_text("[remote]\nurl = secret\n")
    (root / "CREDEN~1.JSO").write_text('{"token": "secret"}')
    (root / "notes").mkdir()
    (root / "notes" / "a.md").write_text("fine")
    return root


@pytest.fixture
def windows_listing(monkeypatch):
    real = os.listdir
    long_names = {"GIT~1": ".git", "CREDEN~1.JSO": "credentials.json"}

    def listdir(path):
        return [long_names.get(n, n) for n in real(path)]

    monkeypatch.setattr(agent_files.os, "listdir", listdir)


@pytest.mark.parametrize("path", ["GIT~1/config", "git~1/config",
                                  "CREDEN~1.JSO"])
def test_a_short_name_alias_is_never_read(project, windows_listing, path):
    with pytest.raises(agent_files.AgentFileError) as caught:
        agent_files.read_path(project, path)
    if os.path.lexists(project.joinpath(*path.split("/"))):
        assert caught.value.status == 403
        assert caught.value.code == "path_not_readable"
    else:
        # A case-sensitive disk (Linux) has no entry under the lower-case
        # spelling at all: not found, which reads nothing either.
        assert caught.value.status == 404


def test_a_short_name_alias_is_never_written(project, windows_listing):
    with pytest.raises(agent_files.AgentFileError) as caught:
        agent_files.write_file(project, "GIT~1/config", "x", None)
    assert caught.value.status in (400, 403)
    assert "secret" in (project / "GIT~1" / "config").read_text()


def test_listed_names_and_case_variants_still_read(project, windows_listing):
    assert agent_files.read_path(project, "notes/a.md")["content"] == "fine"
    # A case variant of a listed name is the same entry on a
    # case-insensitive disk and is re-spelled, not refused.
    if os.path.exists(project / "NOTES"):
        assert agent_files.read_path(project, "NOTES/a.md")["content"] == "fine"
