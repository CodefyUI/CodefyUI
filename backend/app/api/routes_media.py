"""Serve run-produced media inline (#310).

The download routes (``routes_images``, ``routes_models``) force
``application/octet-stream`` because their job is handing the user a file.
This route exists for the opposite job: letting the editor PLAY what a run
produced — a ``<video>`` or ``<img>`` element pointed at ``/api/media/...``
needs a real ``Content-Type``, and (for mp4 seeking) the Range support
``FileResponse`` provides.

Read-only by design: files appear here exclusively through nodes writing
under ``settings.MEDIA_DIR`` (VideoWrite), so there is no upload and no
delete — the auth model stays "GETs are unauthenticated reads", same as
every other download route.
"""

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ..config import settings
from ..core.data_paths import lookup_exists, resolve_under
from ..core.transfer import is_incoming

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/media", tags=["media"])

#: Extension -> Content-Type. An allowlist rather than ``mimetypes.guess``:
#: only kinds a browser can render inline belong here, and a file written
#: with any other suffix stays unreachable through this route.
_MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".gif": "image/gif",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


#: Served inline, so the type declared must be the type the browser uses:
#: a node can write any bytes under a ``.png`` name.
_INLINE_HEADERS = {"X-Content-Type-Options": "nosniff"}


def _safe_path(base_dir: Path, filename: str) -> Path:
    """*filename* resolved under *base_dir*, or a 400 "Invalid filename".

    The rule is :func:`app.core.data_paths.resolve_under` (#483).
    """
    resolved = resolve_under(base_dir, filename)
    if resolved is None:
        raise HTTPException(status_code=400, detail="Invalid filename")
    return resolved


@router.get("")
async def list_media_files():
    """List playable files under the media directory (recursive)."""
    media_dir = settings.MEDIA_DIR
    media_dir.mkdir(parents=True, exist_ok=True)

    files = []
    for f in sorted(media_dir.rglob("*")):
        # A file that resolves out of the folder is listed by nothing: the
        # serve route refuses it, and its size is a fact about a file
        # outside. Resolved for every file, not only a symlink: a link may
        # be a parent folder, and a Windows junction is no symlink to
        # ``is_symlink`` before Python 3.12 while ``rglob`` walks into it.
        # An upload still arriving is judged by the resolved name too, as
        # the serve route judges it.
        if not (f.is_file() and f.suffix.lower() in _MEDIA_TYPES) \
                or is_incoming(f):
            continue
        resolved = resolve_under(media_dir, f.relative_to(media_dir).as_posix())
        if resolved is not None and not is_incoming(resolved):
            files.append({
                "filename": f.relative_to(media_dir).as_posix(),
                "size": f.stat().st_size,
            })
    return files


@router.get("/{filename:path}")
async def serve_media_file(filename: str):
    """Serve one media file inline, with its real Content-Type."""
    media_dir = settings.MEDIA_DIR
    filepath = _safe_path(media_dir, filename)

    # lookup_exists, not exists(): a name longer than the volume holds
    # raised ENAMETOOLONG on Python 3.10-3.12 and answered 500. A transfer's
    # temporary file is not there yet, as the listing already says.
    if not lookup_exists(filepath) or is_incoming(filepath):
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")
    if not filepath.is_file():
        raise HTTPException(status_code=400, detail="Not a file")
    media_type = _MEDIA_TYPES.get(filepath.suffix.lower())
    if media_type is None:
        raise HTTPException(status_code=400, detail="Not a playable media file")

    return FileResponse(path=filepath, media_type=media_type,
                        headers=_INLINE_HEADERS)
