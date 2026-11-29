"""A path a worker recorded never names a file outside this server's data
folders, whatever OS the server runs on (round 7, sec-files).

``core.mounts.translate`` (a ``mount`` row) and ``core.transfer.key_location``
(a ``transfer`` row, and the artifact download route through
``key_path``) join a stored POSIX path onto a local directory. On Windows
a backslash is a separator and a part such as ``C:`` is a drive, so a
string POSIX reads as one harmless name climbs out or switches drives
there. These tests give the functions a Windows root (``PureWindowsPath``)
so the escape shows on every CI host.
"""

from pathlib import PureWindowsPath

import pytest

from app.core import mounts, transfer

WIN_ROOT = PureWindowsPath("D:/codefyui/data")

WINDOWS_SHAPED = [
    "..\\..\\Windows\\win.ini",       # climbs with the other separator
    "sub\\..\\..\\secret.txt",
    "C:/Windows/win.ini",             # switches drive
    "C:secret.txt",                   # drive-relative
    "models/C:/Windows/win.ini",
    "a/b:stream",                     # an alternate data stream
    "a/b\x00.txt",                    # a NUL
]


def _escapes(result):
    if result is None:
        return False
    path = PureWindowsPath(result)
    if path.drive.upper() != WIN_ROOT.drive.upper():
        return True
    parts = path.parts
    return ".." in parts or ":" in "".join(parts[1:]) or "\x00" in result


@pytest.mark.parametrize("stored", WINDOWS_SHAPED)
def test_mount_translate_refuses_windows_shaped_paths(monkeypatch, stored):
    monkeypatch.setattr(mounts, "control_plane_root", lambda: WIN_ROOT)
    monkeypatch.setattr(mounts, "control_plane_label", lambda: "data")
    result = mounts.translate(mounts.BACKEND_MOUNT, "data", stored)
    assert result is None, result


def test_mount_translate_still_maps_a_plain_relative_path(monkeypatch):
    monkeypatch.setattr(mounts, "control_plane_root", lambda: WIN_ROOT)
    monkeypatch.setattr(mounts, "control_plane_label", lambda: "data")
    result = mounts.translate(mounts.BACKEND_MOUNT, "data",
                              "models/runs/exp1/model.pt")
    assert PureWindowsPath(result) == WIN_ROOT / "models/runs/exp1/model.pt"
    assert not _escapes(result)


@pytest.mark.parametrize("key", [
    "models/C:/Windows/win.ini",
    "models/C:secret.pt",
    "media/a/b.mp4:stream",
    "models/a\x00.pt",
])
def test_transfer_key_location_refuses_drive_stream_and_nul(monkeypatch, key):
    monkeypatch.setattr(transfer, "_data_base",
                        lambda first: WIN_ROOT / first
                        if first in transfer.DATA_PLACES else None)
    assert transfer.key_location(key) is None
    assert transfer.key_path("run1", key) is None


def test_transfer_key_location_still_maps_a_written_key(monkeypatch):
    monkeypatch.setattr(transfer, "_data_base",
                        lambda first: WIN_ROOT / first
                        if first in transfer.DATA_PLACES else None)
    first = next(iter(transfer.DATA_PLACES))
    result = transfer.key_location(f"{first}/runs/exp1/model.pt")
    assert result == WIN_ROOT / first / "runs/exp1/model.pt"
