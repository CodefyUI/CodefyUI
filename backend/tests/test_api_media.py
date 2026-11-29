"""The /api/media route: inline playback semantics (#310).

What distinguishes this route from the download routes is the Content-Type —
a browser will only PLAY a clip served with its real mime, so that header is
the contract under test, alongside the same traversal guard every file route
carries.
"""

import pytest


@pytest.fixture
def media_dir(tmp_path, monkeypatch):
    d = tmp_path / "media"
    d.mkdir()
    monkeypatch.setattr("app.config.settings.MEDIA_DIR", d)
    return d


@pytest.mark.asyncio
async def test_serves_gif_inline_with_real_mime(test_client, media_dir):
    payload = b"GIF89a-not-really-but-served-verbatim"
    (media_dir / "clip.gif").write_bytes(payload)

    resp = await test_client.get("/api/media/clip.gif")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/gif"
    assert resp.content == payload
    # inline playback, not a download
    assert "attachment" not in resp.headers.get("content-disposition", "")


@pytest.mark.asyncio
async def test_serves_mp4_from_a_subfolder(test_client, media_dir):
    sub = media_dir / "rollouts"
    sub.mkdir()
    (sub / "run1.mp4").write_bytes(b"\x00\x00\x00 ftypisom")

    resp = await test_client.get("/api/media/rollouts/run1.mp4")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "video/mp4"


@pytest.mark.asyncio
async def test_missing_file_is_404(test_client, media_dir):
    resp = await test_client.get("/api/media/absent.mp4")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_path_traversal_is_refused(test_client, media_dir):
    resp = await test_client.get("/api/media/..%2Fsecret.mp4")
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_unplayable_extension_is_refused(test_client, media_dir):
    (media_dir / "notes.txt").write_bytes(b"text")
    resp = await test_client.get("/api/media/notes.txt")
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_list_walks_subfolders_with_posix_names(test_client, media_dir):
    (media_dir / "a.gif").write_bytes(b"x")
    sub = media_dir / "deep"
    sub.mkdir()
    (sub / "b.mp4").write_bytes(b"y")
    (media_dir / "ignored.txt").write_bytes(b"z")

    resp = await test_client.get("/api/media")
    assert resp.status_code == 200
    names = {item["filename"] for item in resp.json()}
    assert names == {"a.gif", "deep/b.mp4"}


# ── round 7 hardening (sec-files) ───────────────────────────────────────


@pytest.mark.asyncio
async def test_name_too_long_for_the_volume_is_404_not_500(test_client,
                                                           media_dir):
    # One component past what the volume stores: Path.exists() raises
    # ENAMETOOLONG on Python 3.10-3.12 instead of answering False, and this
    # open GET answered 500 with a traceback in the log.
    resp = await test_client.get("/api/media/" + "a" * 300 + ".mp4")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_served_media_is_not_sniffed(test_client, media_dir):
    # Inline on purpose, so the declared type must be the one the browser
    # uses: a node can write anything under a .png name.
    (media_dir / "x.png").write_bytes(b"<html><script>alert(1)</script>")
    resp = await test_client.get("/api/media/x.png")
    assert resp.status_code == 200
    assert resp.headers["x-content-type-options"] == "nosniff"


@pytest.mark.asyncio
async def test_a_file_still_arriving_is_not_served(test_client, media_dir):
    # The listing hides a transfer's temporary file (core.transfer); the
    # serve route used to hand it out by name, half written.
    from app.core.transfer import INCOMING_PREFIX

    # Named .mp4 on purpose: the suffix check alone would let it through.
    arriving = media_dir / f"{INCOMING_PREFIX}abc123.mp4"
    arriving.write_bytes(b"partial")
    name = arriving.relative_to(media_dir).as_posix()
    resp = await test_client.get(f"/api/media/{name}")
    assert resp.status_code == 404


def _symlink_or_skip(link, target, *, directory=False):
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError):
        pytest.skip("this platform cannot create symlinks here")


@pytest.mark.asyncio
async def test_symlink_out_of_the_media_folder_is_refused(test_client,
                                                          media_dir,
                                                          tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.mp4").write_bytes(b"secret")
    _symlink_or_skip(media_dir / "leak.mp4", outside / "secret.mp4")
    _symlink_or_skip(media_dir / "dir", outside, directory=True)

    assert (await test_client.get("/api/media/leak.mp4")).status_code == 400
    assert (await test_client.get("/api/media/dir/secret.mp4")).status_code \
        == 400
    listed = {f["filename"] for f in
              (await test_client.get("/api/media")).json()}
    assert "leak.mp4" not in listed
    assert "dir/secret.mp4" not in listed


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [
    "..%5Csecret.mp4",          # a Windows separator
    "C:%5Cwindows%5Cx.mp4",     # a drive
    "clip.mp4%3A%24DATA",       # an NTFS alternate data stream
    "%2e%2e%2fsecret.mp4",      # encoded dots and slash
    "%252e%252e%252fsecret.mp4",  # double-encoded
])
async def test_windows_shaped_and_encoded_names_never_escape(test_client,
                                                             media_dir,
                                                             tmp_path, name):
    (tmp_path / "secret.mp4").write_bytes(b"secret")
    resp = await test_client.get(f"/api/media/{name}")
    assert resp.status_code in (400, 404)
    assert resp.content != b"secret"


@pytest.mark.asyncio
async def test_a_folder_link_that_is_not_a_symlink_is_not_listed_through(
        test_client, media_dir, tmp_path, monkeypatch):
    """A Windows junction reads as no symlink to ``is_symlink`` (before
    Python 3.12), so ``rglob`` walks into it and the file below is no
    symlink either. Simulated here: a folder symlink, ``rglob`` walking
    into links and ``is_symlink`` answering False, as for a junction. Not
    run on native NTFS."""
    from pathlib import Path

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.mp4").write_bytes(b"secret")
    _symlink_or_skip(media_dir / "junction", outside, directory=True)
    import os

    def rglob_into_links(self, pattern):
        # What rglob does with a junction: walks into it.
        assert pattern == "*"
        for top, dirs, files in os.walk(self, followlinks=True):
            for name in dirs + files:
                yield Path(top) / name

    monkeypatch.setattr(Path, "rglob", rglob_into_links)
    monkeypatch.setattr(Path, "is_symlink", lambda self: False)
    listed = {f["filename"] for f in
              (await test_client.get("/api/media")).json()}
    assert "junction/secret.mp4" not in listed


@pytest.mark.asyncio
async def test_a_link_to_an_upload_still_arriving_is_not_listed(test_client,
                                                                media_dir):
    """The serve route judges the resolved name (404); the listing judged
    the link's own name and listed it."""
    from app.core.transfer import INCOMING_PREFIX

    (media_dir / f"{INCOMING_PREFIX}abc.mp4").write_bytes(b"partial")
    _symlink_or_skip(media_dir / "alias.mp4", media_dir / f"{INCOMING_PREFIX}abc.mp4")
    listed = {f["filename"] for f in
              (await test_client.get("/api/media")).json()}
    assert "alias.mp4" not in listed
    assert (await test_client.get("/api/media/alias.mp4")).status_code == 404
