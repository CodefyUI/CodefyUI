"""A zip member may not name a drive in ANY segment (round 7, sec-install).

``_zip_member_path`` refused ``D:x`` only as the first segment. On Windows,
``Path("C:/dest").joinpath("pkg", "D:evil.py")`` is ``D:evil.py``: a later
segment with a drive replaces everything before it, so the member is
written outside the destination. A colon in any segment is also an NTFS
alternate data stream, which no plugin needs.
"""
from __future__ import annotations

from pathlib import PurePosixPath, PureWindowsPath

import pytest

from app.core.plugins import github


@pytest.mark.parametrize("name", [
    "pkg/D:evil.py", "pkg/sub/C:evil.py", "pkg\\D:evil.py", "D:evil.py",
    "pkg/file.py:stream",
])
def test_a_drive_or_stream_in_any_segment_is_refused(name):
    assert github._zip_member_path(name) is None


def test_the_windows_join_really_escapes():
    # Why the rule exists: the join the extractor makes, under Windows rules.
    parts = PurePosixPath("pkg/D:evil.py").parts
    joined = PureWindowsPath("C:/dest").joinpath(*parts)
    assert not str(joined).startswith("C:\\dest")


def test_ordinary_members_still_pass():
    assert github._zip_member_path("pkg/nodes/a.py") == PurePosixPath("pkg/nodes/a.py")
    assert github._zip_member_path("pkg\\nodes\\a.py") == PurePosixPath("pkg/nodes/a.py")


# -- round 7 cross-review, finding 12: names Windows cannot store as spelled --


@pytest.mark.parametrize("name", [
    "pkg/NUL.txt", "pkg/CON", "pkg/con", "pkg/com1.py", "pkg/LPT9", "pkg/aux .py",
    "pkg/.. /evil.py", "pkg/a.py.", "pkg/a.py ", "pkg/dir./a.py",
    "pkg/a?.py", "pkg/a*.py", "pkg/a<b.py", "pkg/a|b.py", 'pkg/a"b.py',
    "pkg/a\x01b.py", "pkg/\x7f.py", "pkg/...",
])
def test_a_segment_windows_reads_differently_is_refused(name):
    assert github._zip_member_path(name) is None


@pytest.mark.parametrize("name", [
    "pkg/console.py", "pkg/nodes/auxiliary.py", "pkg/.hidden", "pkg/a.b.c.py",
    "pkg/nodes/", "./pkg/a.py", "pkg/con_fig.json",
])
def test_ordinary_names_near_the_rule_still_pass(name):
    assert github._zip_member_path(name) is not None


def test_the_extractor_refuses_such_a_member(tmp_path):
    import zipfile

    archive = tmp_path / "p.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("pkg/plugin.toml", "")
        zf.writestr("pkg/NUL.py", "X = 1\n")
    dest = tmp_path / "out"
    dest.mkdir()
    with pytest.raises(github.SourceRefused) as caught:
        github._extract_zip(archive, dest)
    assert caught.value.reason == "unsafe_member"
