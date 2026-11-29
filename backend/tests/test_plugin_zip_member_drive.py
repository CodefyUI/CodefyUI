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
