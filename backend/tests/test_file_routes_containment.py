"""The flat file routes (images, files, models) never reach out of their
folder: not through a symlink planted in it, not through a Windows-shaped
or encoded name (round 7, sec-files).

Each route keeps its own folder and extension list, so one parametrized
table covers the three of them with the same inputs.
"""

import pytest

ROUTES = [
    # (prefix, settings attribute, an extension the route accepts)
    ("/api/images", "IMAGES_DIR", ".png"),
    ("/api/files", "DATA_FILES_DIR", ".csv"),
    ("/api/models", "MODELS_DIR", ".pt"),
]


def _symlink_or_skip(link, target, *, directory=False):
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError):
        pytest.skip("this platform cannot create symlinks here")


@pytest.fixture(params=ROUTES, ids=[r[0] for r in ROUTES])
def route(request, tmp_path, monkeypatch):
    prefix, attr, ext = request.param
    folder = tmp_path / "kind"
    folder.mkdir()
    monkeypatch.setattr(f"app.config.settings.{attr}", folder)
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / f"secret{ext}"
    secret.write_bytes(b"SECRET-BYTES")
    return prefix, folder, ext, secret


@pytest.mark.asyncio
async def test_symlink_out_is_not_listed_served_or_deleted(test_client, route):
    prefix, folder, ext, secret = route
    _symlink_or_skip(folder / f"leak{ext}", secret)
    (folder / f"own{ext}").write_bytes(b"mine")

    listed = {f["filename"] for f in (await test_client.get(prefix)).json()}
    assert listed == {f"own{ext}"}

    resp = await test_client.get(f"{prefix}/download/leak{ext}")
    assert resp.status_code == 400
    assert resp.content != b"SECRET-BYTES"

    resp = await test_client.delete(f"{prefix}/leak{ext}")
    assert resp.status_code == 400
    assert secret.read_bytes() == b"SECRET-BYTES"


@pytest.mark.asyncio
async def test_upload_through_a_symlink_out_is_refused(test_client, route):
    prefix, folder, ext, secret = route
    _symlink_or_skip(folder / f"leak{ext}", secret)
    resp = await test_client.post(
        f"{prefix}/upload",
        files={"file": (f"leak{ext}", b"OVERWRITTEN", "application/octet-stream")},
    )
    assert resp.status_code == 400
    assert secret.read_bytes() == b"SECRET-BYTES"


@pytest.mark.asyncio
async def test_symlink_inside_the_folder_still_works(test_client, route):
    prefix, folder, ext, _ = route
    (folder / f"real{ext}").write_bytes(b"real")
    _symlink_or_skip(folder / f"alias{ext}", folder / f"real{ext}")
    listed = {f["filename"] for f in (await test_client.get(prefix)).json()}
    assert f"alias{ext}" in listed
    resp = await test_client.get(f"{prefix}/download/alias{ext}")
    assert resp.status_code == 200
    assert resp.content == b"real"


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", [
    "..%2Foutside%2Fsecret{ext}",
    "..%5Coutside%5Csecret{ext}",           # Windows separator
    "%2e%2e/outside/secret{ext}",           # encoded dots
    "%252e%252e%252foutside%252fsecret{ext}",  # double-encoded
    "C:%5Coutside%5Csecret{ext}",           # a drive
    "secret{ext}%3A%3A%24DATA",             # an alternate data stream
    "secret{ext}%00.txt",                   # a NUL
])
async def test_traversal_shapes_never_reach_outside(test_client, route, shape):
    prefix, folder, ext, secret = route
    name = shape.format(ext=ext)
    resp = await test_client.get(f"{prefix}/download/{name}")
    assert resp.status_code in (400, 404), (name, resp.status_code)
    assert resp.content != b"SECRET-BYTES"


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", [
    "..\\..\\evil{ext}",       # Windows separators
    "C:evil{ext}",             # a drive-relative name
    "evil{ext}:stream",        # an alternate data stream
    "com1{ext}",               # a Windows device
    "/abs/evil{ext}",          # absolute: only the last part is kept
])
async def test_windows_shaped_upload_names_stay_in_the_folder(test_client,
                                                              route, filename):
    prefix, folder, ext, _ = route
    name = filename.format(ext=ext)
    resp = await test_client.post(
        f"{prefix}/upload",
        files={"file": (name, b"x", "application/octet-stream")},
    )
    parent = folder.parent
    assert {p.name for p in parent.iterdir()} == {"kind", "outside"}
    if resp.status_code == 200:
        stored = resp.json()["filename"]
        assert "/" not in stored and "\\" not in stored and ":" not in stored
        assert (folder / stored).is_file()
    else:
        assert resp.status_code == 400
