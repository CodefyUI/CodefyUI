"""The only place this project talks to GitHub about a plugin.

Three requests, and each one has a different failure worth telling apart:
resolve a ref to a commit, read that commit's manifest, download that
commit's tarball. They were three ad-hoc ``urlopen`` calls in the CLI, each
translating ``HTTPError`` into its own sentence, and the sentences did not
say the same thing about the same failure. A GUI cannot work from sentences
at all, so the answer here is :class:`~.errors.GitHubError` with a
``status``: 404 is a typo in the repo name and 422 a ref that does not
resolve, 403 is usually the rate limit, and ``None`` means the request never
reached GitHub -- three different next steps for the user, and none of them
recoverable from message text.

The message is GitHub's own when GitHub sent one. Its JSON bodies say
"Not Found", "API rate limit exceeded for ...", "Bad credentials"; the HTTP
reason phrase says "Forbidden" for all three. Quoting the body is what makes
a rate-limited install say so.

``CODEFYUI_GITHUB_TOKEN`` is read from the environment at CALL time, not at
import: a server process that gains a token must not have to restart to use
it. It is attached as a bearer header and never logged, echoed, or put in an
exception -- this module logs nothing at all, which is the cheapest way to
be sure -- and never carried across a redirect, which is the one way it
could leave GitHub's own hosts (see :func:`_request`).

The archive extraction at the bottom is shared with local sources
(:mod:`.local`): a ``.zip`` or ``.tar.gz`` from a USB stick is held to the
same member-count, size and traversal rules as a codeload tarball.

The download is streamed rather than read whole, and takes a *cancel_check*
and a *progress* callback, because the caller may be a job the user can stop
from a browser: a 100 MB read inside one ``resp.read()`` is a Stop button
that does nothing for a minute and a progress bar with two frames.
"""

from __future__ import annotations

import gzip
import http.client
import json
import os
import re
import stat
import tarfile
import time
import urllib.request
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError

from app.core.plugin_loader import MANIFEST_FILENAME

from .errors import (
    GitHubError,
    ManifestError,
    PluginCancelled,
    PluginInstallError,
    SourceRefused,
)

USER_AGENT = "cdui-plugin-installer/0.1"
MAX_TARBALL_BYTES = 100 * 1024 * 1024  # 100 MB

#: How much a tarball may unpack to. :data:`MAX_TARBALL_BYTES` caps the
#: COMPRESSED stream, and gzip of a file of zeroes runs to about 1000:1 --
#: so 100 MB off the wire is tens of gigabytes on the disk, written into the
#: user's plugin directory before anything downstream gets a chance to
#: object. Five times the download cap is generous for real source (a
#: repository of text compresses maybe 4:1) and nowhere near a bomb.
MAX_EXTRACTED_BYTES = 500 * 1024 * 1024  # 500 MB

#: How much of a manifest this build will read. A ``cdui.plugin.toml`` that
#: describes a plugin is a few hundred bytes and the largest one in this
#: repository is under 2 KB; a megabyte is "somebody generated it" and still
#: nowhere near a file whose only purpose is to be read into memory by a
#: server that has not agreed to install anything yet.
MAX_MANIFEST_BYTES = 1 * 1024 * 1024  # 1 MB

#: Read size for the tarball stream. Small enough that a cancel is felt
#: immediately on a slow link, large enough that a 100 MB download is not
#: 1600 syscalls.
CHUNK_BYTES = 64 * 1024

#: Minimum seconds between two ``progress`` calls. Four frames a second is
#: smooth to a human and is orders of magnitude fewer events than one per
#: 64 KB chunk would send down a WebSocket. The first and last frames are
#: forced past it -- a download that finishes inside a throttle window would
#: otherwise leave the bar stopped at 97%.
PROGRESS_MIN_INTERVAL_S = 0.25


def _request(url: str) -> urllib.request.Request:
    """The request every call here sends, token and all.

    Unauthenticated GitHub allows 60 requests an hour per IP, which a
    classroom behind one NAT exhausts in a morning -- ``CODEFYUI_GITHUB_TOKEN``
    is how a school raises that. Read here, per request, so a token exported
    after the server started still works; nothing caches it, so no copy of it
    outlives the call.

    The token goes in as an UNREDIRECTED header, which is what stops it
    following a 30x to somebody else's host. ``urllib``'s redirect handler
    builds the next request out of ``req.headers`` verbatim (Python 3.11 does
    not strip credentials), and ``codeload.github.com`` redirects a tarball to
    ``objects.githubusercontent.com`` as a matter of course -- so the default
    behaviour is to hand a school's GitHub token to whatever host a redirect
    names. ``add_unredirected_header`` is ``urllib``'s own answer to "this one
    must not survive a redirect": it is sent on THIS request and dropped from
    every request built out of it.

    Stricter than comparing hosts, deliberately: a same-host redirect (the
    301 a renamed repository answers with) also loses the token and retries
    without it, which costs the rate limit on a public repo. Keeping it for
    that case would mean this module owning a ``urllib`` opener -- a
    process-wide object a library has no business installing -- to save an
    authenticated retry nobody has asked for.
    """
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    token = os.environ.get("CODEFYUI_GITHUB_TOKEN")
    if token:
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return req


def _from_http_error(exc: HTTPError) -> GitHubError:
    """An :class:`~.errors.GitHubError` carrying GitHub's own words.

    The body is JSON with a ``message`` on every GitHub API error, and that
    message is the one that distinguishes the three things a 403 can mean.
    Anything unreadable falls back to the HTTP reason phrase, which is at
    least always there.
    """
    message = ""
    try:
        body = exc.read()
    except Exception:  # a body that cannot be read is not the failure to report
        body = b""
    if body:
        try:
            payload = json.loads(body.decode("utf-8", "replace"))
        except ValueError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("message"), str):
            message = payload["message"]
    return GitHubError(message or str(exc.reason), status=exc.code)


def _from_url_error(exc: BaseException) -> GitHubError:
    """A :class:`~.errors.GitHubError` for a request that never got a status.

    DNS, TLS, a refused connection, a timeout: no HTTP status exists, and
    ``None`` is what tells the caller to talk about the network rather than
    about the repository name.
    """
    return GitHubError(str(getattr(exc, "reason", exc)), status=None)


def _discard(path: Path) -> None:
    """Delete a partial download, never raising over it.

    Cleanup runs while another exception is in flight, and a file the
    filesystem will not let go of must not replace the failure that is
    actually worth reporting.
    """
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _gh_get(
    url: str, timeout: float = 30.0, *, max_bytes: int | None = None
) -> bytes:
    """GET *url* from GitHub, or raise :class:`~.errors.GitHubError`.

    Every request in this module goes through here, so the token, the user
    agent and the two shapes of failure are decided once.

    The whole ``OSError`` family is caught, not just ``URLError``: the
    connection is still open while the body is being read, so a reset peer,
    a TLS error or a timeout DURING ``resp.read()`` arrives as a bare
    ``OSError`` rather than through ``urlopen``'s translation. Left uncaught,
    those left this module as themselves and reached callers that read an
    ``OSError`` as "the file is not there" -- a dropped connection reported
    as a manifest that is not a manifest. Every one of them is a transport
    failure with no HTTP status, which is exactly what ``None`` says.

    ``http.client.HTTPException`` is caught alongside them because it is NOT
    an ``OSError``: ``InvalidURL`` -- what a ref with a space or a control
    character in it becomes by the time ``putrequest`` sees the URL -- would
    otherwise travel out of here as itself, past every caller that catches
    ``GitHubError`` and past the CLI's ``except RuntimeError``, and turn a
    bad ref into a traceback.

    *max_bytes* caps the body. ``None`` -- what the API calls use -- reads it
    whole, because a commit object is whatever GitHub decides it is; a caller
    that knows how big its answer may legitimately be passes the cap in and
    gets a :class:`~.errors.ManifestError` rather than a read that a hostile
    repository decides the length of.
    """
    req = _request(url)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if max_bytes is None:
                return resp.read()
            # One byte past the cap: enough to know it was exceeded, and the
            # rest of the response is never pulled off the socket.
            body = resp.read(max_bytes + 1)
            if len(body) > max_bytes:
                raise ManifestError(
                    f"The file at {url} is larger than "
                    f"{max_bytes // 1024} KB."
                )
            return body
    except HTTPError as exc:
        raise _from_http_error(exc) from exc
    except (OSError, http.client.HTTPException) as exc:
        raise _from_url_error(exc) from exc


#: The commit URL in GitHub's own answer, which names the repository it
#: SERVED rather than the one that was asked for. Anchored on
#: ``api.github.com`` and on the ``/repos/<owner>/<repo>/commits/`` shape
#: because that host is the only one whose word is taken for this: the field
#: is GitHub's, never repository content, and anything of another shape --
#: a proxy that rewrote it, a stub with half a commit in it -- leaves the
#: requested pair standing instead.
_COMMIT_URL = re.compile(
    r"^https://api\.github\.com/repos/([^/]+)/([^/]+)/commits/"
)


@dataclass(frozen=True)
class ResolvedRef:
    """One commit, and the repository GitHub answered from.

    ``owner``/``repo`` are not always the pair that was asked for. A
    repository that was renamed or moved to another org keeps answering at
    its old address forever, through a 301 ``urlopen`` follows, so an
    install recorded before the move asks under a name that no longer names
    anything -- while every rule downstream (which catalog id this
    repository may claim, whether the badge is earned) is about the
    repository it actually IS.
    """

    sha: str
    owner: str
    repo: str


def resolve_ref(owner: str, repo: str, ref: str) -> ResolvedRef:
    """Resolve tag / branch / short-sha to a commit, and say whose it is.

    The failure is re-raised naming the repository and the ref, because
    GitHub's own "Not Found" answers a question the user never asked out
    loud: it is the repo, the ref, or the spelling of either, and only the
    caller's sentence can say which three things to check. The ``status``
    rides along unchanged.

    A 200 that is not JSON is a failure too, and its own one: a captive
    portal, a school proxy's block page or a transparent MITM all answer
    "200 OK" with HTML. That is a ``json.JSONDecodeError`` -- a ``ValueError``
    that no caller of this function catches -- so it becomes a
    :class:`~.errors.GitHubError` with no status, because whatever answered
    was not GitHub.

    The repository comes back beside the sha because GitHub has already said
    it: the commit carries its own canonical ``url``, so following a rename
    costs nothing here and a second request everywhere else.
    """
    target = ref or "HEAD"
    url = f"https://api.github.com/repos/{owner}/{repo}/commits/{target}"
    try:
        body = _gh_get(url)
    except GitHubError as exc:
        if exc.status is None:
            raise GitHubError(
                f"GitHub API request failed: {exc}", status=None
            ) from exc
        raise GitHubError(
            f"GitHub API returned {exc.status} for {owner}/{repo}@{target}: {exc}",
            status=exc.status,
        ) from exc
    try:
        data = json.loads(body)
    except ValueError as exc:
        raise GitHubError(
            f"GitHub API request for {owner}/{repo}@{target} did not return "
            f"JSON; something on the way answered instead of GitHub",
            status=None,
        ) from exc
    sha = data.get("sha") if isinstance(data, dict) else None
    if not sha:
        raise GitHubError(
            f"GitHub API response for {owner}/{repo}@{target} is missing 'sha'"
        )
    served = data.get("url")
    match = _COMMIT_URL.match(served) if isinstance(served, str) else None
    if match is None:
        return ResolvedRef(sha=sha, owner=owner, repo=repo)
    return ResolvedRef(sha=sha, owner=match.group(1), repo=match.group(2))


def resolve_sha(owner: str, repo: str, ref: str) -> str:
    """The full 40-char SHA alone, for a caller that has the repository.

    :func:`resolve_ref` with its second half dropped: ``cdui plugin info``
    and ``cdui plugin update`` ask what a ref points at and already know
    which repository they asked about.
    """
    return resolve_ref(owner, repo, ref).sha


def fetch_manifest_text(owner: str, repo: str, sha: str) -> str:
    """The ``cdui.plugin.toml`` of one commit, as text.

    Read from ``raw.githubusercontent.com`` at a full SHA rather than out of
    the tarball, so that inspecting a plugin -- which is what a person does
    BEFORE agreeing to install it -- costs one small file instead of the
    whole repository. Pinning the SHA is what makes the manifest that was
    shown the manifest that gets installed.

    Raises :class:`~.errors.GitHubError` like everything else here, and
    ``UnicodeDecodeError`` for a file that is not UTF-8 -- a manifest that
    is not text is a disk answer, not a network one, and its caller can say
    something better than "request failed".

    Capped at :data:`MAX_MANIFEST_BYTES`. A manifest is read on the way to a
    consent screen, before anybody has agreed to anything, and the server
    keeps a whole one per stored inspection: an unbounded read means the file
    at the other end decides how much of this process's memory a repository
    nobody trusts gets to occupy, thirty-two times over.
    """
    url = f"https://raw.githubusercontent.com/{owner}/{repo}/{sha}/{MANIFEST_FILENAME}"
    return _gh_get(url, max_bytes=MAX_MANIFEST_BYTES).decode("utf-8")


def _content_length(resp: object) -> int | None:
    """The response's ``Content-Length``, or ``None`` when it has none.

    ``None`` rather than 0: a progress bar told the total is zero renders as
    finished, while one told nothing renders as counting up, which is the
    truth about a chunked response.
    """
    headers = getattr(resp, "headers", None)
    raw = headers.get("Content-Length") if headers is not None else None
    try:
        total = int(raw)
    except (TypeError, ValueError):
        return None
    return total or None


def download_tarball(
    owner: str,
    repo: str,
    sha: str,
    dest: Path,
    *,
    cancel_check: Callable[[], bool] | None = None,
    progress: Callable[[int, int | None], None] | None = None,
) -> None:
    """Stream one commit's tarball to *dest*.

    Streamed, and cancelled BETWEEN CHUNKS, because the caller may be a job
    a browser can stop: a check that only ran between whole downloads would
    not be reached until the download the user is trying to stop had
    finished.

    *progress* is called ``(bytes_done, bytes_total_or_None)`` at most every
    :data:`PROGRESS_MIN_INTERVAL_S`, always once before the first byte and
    always once after the last.

    Nothing partial is left behind. A cancelled or over-cap download removes
    *dest*, so no caller can mistake half a tarball for a file it may open.
    """
    url = f"https://codeload.github.com/{owner}/{repo}/tar.gz/{sha}"
    req = _request(url)
    bytes_read = 0
    total: int | None = None
    last_report = 0.0
    reported = False

    def _report(*, force: bool) -> None:
        nonlocal last_report, reported
        if progress is None:
            return
        now = time.monotonic()
        if not force and reported and now - last_report < PROGRESS_MIN_INTERVAL_S:
            return
        last_report = now
        reported = True
        progress(bytes_read, total)

    try:
        with urllib.request.urlopen(req, timeout=60.0) as resp, dest.open("wb") as fout:
            total = _content_length(resp)
            _report(force=True)
            while True:
                chunk = resp.read(CHUNK_BYTES)
                if not chunk:
                    break
                bytes_read += len(chunk)
                if bytes_read > MAX_TARBALL_BYTES:
                    cap_mb = MAX_TARBALL_BYTES // (1024 * 1024)
                    raise PluginInstallError(
                        f"Tarball exceeds {cap_mb} MB limit.",
                        hint=(
                            f"{owner}/{repo}@{sha[:7]} is larger than the "
                            f"{cap_mb} MB this build will download; nothing "
                            f"was kept."
                        ),
                    )
                fout.write(chunk)
                if cancel_check is not None and cancel_check():
                    raise PluginCancelled(
                        f"download of {owner}/{repo}@{sha[:7]} cancelled"
                    )
                _report(force=False)
            _report(force=True)
    except HTTPError as exc:
        _discard(dest)
        raise _from_http_error(exc) from exc
    except (URLError, TimeoutError) as exc:
        _discard(dest)
        raise _from_url_error(exc) from exc
    except BaseException:
        # Everything else -- the cap, a cancel, a disk error, Ctrl-C -- leaves
        # the same rule behind it: no half a tarball where a caller looks.
        _discard(dest)
        raise


#: How many members an archive may hold. A plugin is a few dozen files; a
#: generous ceiling still stops an archive whose index alone is the attack,
#: where each member is empty and the size cap never trips.
MAX_ARCHIVE_MEMBERS = 20_000

#: Top-level names an archive tool adds that are not part of the plugin.
#: macOS "Compress" writes ``__MACOSX/`` beside the folder it zips, and a
#: classroom zip made on a Mac would otherwise have two top-level
#: directories and no root.
_IGNORED_TOP_LEVEL = frozenset({"__MACOSX", ".DS_Store"})


def check_caps(name: str, members: int, unpacked: int) -> None:
    """Refuse an archive past the member-count or the unpacked-size cap."""
    if members > MAX_ARCHIVE_MEMBERS:
        raise SourceRefused(
            f"{name} holds more than {MAX_ARCHIVE_MEMBERS} files.",
            reason="too_many_files",
            hint=(
                f"It lists {members} members; nothing was unpacked."
            ),
        )
    if unpacked > MAX_EXTRACTED_BYTES:
        cap_mb = MAX_EXTRACTED_BYTES // (1024 * 1024)
        raise SourceRefused(
            f"{name} unpacks to more than {cap_mb} MB.",
            reason="too_large",
            hint=(
                f"Its members add up to {unpacked // (1024 * 1024)} MB, "
                f"which is past the {cap_mb} MB this build will write; "
                f"nothing was unpacked."
            ),
        )


def _extract_tar(tar_path: Path, dest_dir: Path) -> None:
    """Unpack a gzip tarball into *dest_dir* under every cap.

    ``filter="data"`` is the load-bearing argument: without it a tarball can
    write outside *dest_dir* through ``../`` members, absolute paths, links
    and device nodes.

    The unpacked size and the member count are added up BEFORE a single
    member is written, because the alternative is finding out at the point
    where the disk is already full: ``filter="data"`` says where the bytes
    may go and nothing says how many there may be, and the ratio between the
    two caps is gzip's, not the author's. The index has to be read to do it,
    which for a gzip stream means decompressing it once more than a bare
    ``extractall`` would.

    Every ``tarfile`` failure becomes a :class:`~.errors.SourceRefused`. A
    truncated download and a file that is not a gzip at all both arrive here
    as ``TarError``, which no caller of an installer has any reason to know
    about. A tarball the data filter REFUSED is told apart from those two,
    because "retry the install" is exactly the wrong advice to give about one
    that tried to escape.
    """
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            members = tf.getmembers()
            check_caps(
                tar_path.name, len(members), sum(member.size for member in members)
            )
            tf.extractall(dest_dir, filter="data", members=members)
    except tarfile.FilterError as exc:
        # FIRST, because ``FilterError`` IS a ``TarError``: an absolute path,
        # a link pointing out of the destination, a device node -- every
        # refusal ``filter="data"`` makes -- would otherwise be reported by
        # the clause below as a transient read failure.
        raise SourceRefused(
            f"{tar_path.name} holds a member this build will not unpack.",
            reason="unsafe_member",
            hint=(
                f"A plugin tarball may not write outside the directory it is "
                f"unpacked into, and may not carry links that point outside "
                f"it, or device files: {exc}"
            ),
        ) from exc
    except (tarfile.TarError, EOFError, zlib.error, gzip.BadGzipFile) as exc:
        raise SourceRefused(
            f"{tar_path.name} could not be unpacked.",
            reason="unreadable",
            hint=f"tarfile could not read it ({exc}); retry the install.",
        ) from exc


def _zip_member_path(name: str) -> PurePosixPath | None:
    """The relative path a zip member names, or ``None`` when it escapes or
    names something not every OS can store.

    Backslashes are read as separators because Windows tools write them, and
    a member that is absolute, names a drive, or has a ``..`` segment is
    refused rather than cleaned up: an archive that tries it is not one to
    second-guess.

    Every other segment must be a name a file can have on every OS, by the
    same rule an upload's name meets (``data_paths.check_file_name``): no
    colon (a later ``pkg/D:x`` replaces everything joined before it on
    Windows, and elsewhere in a name it is an NTFS alternate data stream),
    no control or Windows-reserved character (``<>"|?*``), not only dots,
    and no device name (``CON``, ``nul.txt``, ``com1.py``). A segment may
    not END in a dot or a space either: Windows drops them, so ``a.py.`` and
    ``.. `` would be written as a different name from the one checked.
    """
    from app.core.data_paths import UnstorableName, check_file_name

    parts = PurePosixPath(name.replace("\\", "/")).parts
    if not parts or name.startswith(("/", "\\")):
        return None
    kept = []
    for part in parts:
        if part in ("", "."):
            continue
        if part == ".." or part.endswith((".", " ")):
            return None
        try:
            check_file_name(part)
        except UnstorableName:
            return None
        kept.append(part)
    return PurePosixPath(*kept)


def _extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Unpack a zip into *dest_dir* under the same caps as a tarball.

    ``zipfile`` has no data filter, so the three things it would refuse are
    checked here per member: a path that leaves *dest_dir*, a symbolic link
    (recorded in the Unix mode bits), and anything that is neither a file
    nor a directory. The declared sizes are checked up front and the real
    bytes again while writing, because a zip's header states a size and the
    stream behind it does not have to agree.
    """
    try:
        with zipfile.ZipFile(zip_path) as zf:
            infos = zf.infolist()
            check_caps(
                zip_path.name, len(infos), sum(info.file_size for info in infos)
            )
            root = dest_dir.resolve()
            written = 0
            for info in infos:
                relative = _zip_member_path(info.filename)
                mode = (info.external_attr >> 16) & 0o170000
                if relative is None or mode not in (0, stat.S_IFREG, stat.S_IFDIR):
                    raise SourceRefused(
                        f"{zip_path.name} holds a member this build will not "
                        f"unpack.",
                        reason="unsafe_member",
                        hint=(
                            f"{info.filename!r}: a plugin archive may not "
                            f"write outside the directory it is unpacked "
                            f"into, and may not carry links or device files."
                        ),
                    )
                if not relative.parts:
                    continue
                target = root.joinpath(*relative.parts)
                if not target.resolve().is_relative_to(root):
                    # The write site's own containment check, whatever the
                    # name check above decided (an existing link, a rule a
                    # future platform reads differently).
                    raise SourceRefused(
                        f"{zip_path.name} holds a member this build will not "
                        f"unpack.",
                        reason="unsafe_member",
                        hint=f"{info.filename!r} would be written outside "
                             f"the directory it is unpacked into.",
                    )
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open("wb") as out:
                    while True:
                        chunk = src.read(CHUNK_BYTES)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > MAX_EXTRACTED_BYTES:
                            check_caps(zip_path.name, 0, written)
                        out.write(chunk)
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, zlib.error,
            NotImplementedError, RuntimeError) as exc:
        # ``RuntimeError`` is what an encrypted member raises, and
        # ``NotImplementedError`` an unsupported compression method. Neither
        # is a SourceRefused, so the clause cannot swallow the refusals above.
        if isinstance(exc, PluginInstallError):
            raise
        raise SourceRefused(
            f"{zip_path.name} could not be unpacked.",
            reason="unreadable",
            hint=f"zipfile could not read it ({exc}).",
        ) from exc


def archive_format(path: Path) -> str | None:
    """``"zip"``, ``"tar"`` (gzip), or ``None`` for a name this build does not
    unpack. Decided by the file name, which is what a person picks a file by."""
    name = path.name.lower()
    if name.endswith(".zip"):
        return "zip"
    if name.endswith((".tar.gz", ".tgz")):
        return "tar"
    return None


def plugin_root(dest_dir: Path, *, label: str) -> Path:
    """Where the manifest is in an unpacked archive: at its root, or one level
    down in its single top-level directory.

    Both shapes occur in the wild: a zip of a folder's CONTENTS has the
    manifest at the root, a zip of the FOLDER has one directory. Anything
    else (two directories, none) has no root that can be told apart from a
    guess, and is refused. ``__MACOSX`` and ``.DS_Store`` do not count.
    """
    if (dest_dir / MANIFEST_FILENAME).is_file():
        return dest_dir
    roots = [
        p for p in sorted(dest_dir.iterdir())
        if p.is_dir() and p.name not in _IGNORED_TOP_LEVEL
    ]
    if len(roots) != 1:
        raise SourceRefused(
            f"{label} has no {MANIFEST_FILENAME} at its root and no single "
            f"top-level directory.",
            reason="layout",
            hint=(
                f"It unpacked to {len(roots)} directories: "
                f"{', '.join(p.name for p in roots) or '(none)'}. Put the "
                f"manifest at the root, or zip the plugin's one folder."
            ),
        )
    return roots[0]


def extract_archive(archive: Path, dest_dir: Path) -> Path:
    """Unpack a ``.zip``/``.tar.gz``/``.tgz`` and return the plugin's root.

    The local-archive road: the same caps and the same refusals as a GitHub
    tarball, with a looser layout rule (see :func:`plugin_root`), because a
    file somebody zipped by hand is not shaped by codeload.
    """
    fmt = archive_format(archive)
    if fmt is None:
        raise SourceRefused(
            f"{archive.name} is not an archive this build unpacks.",
            reason="not_supported",
            hint="Use a .zip, .tar.gz or .tgz file, or the plugin's folder.",
        )
    if fmt == "zip":
        _extract_zip(archive, dest_dir)
    else:
        _extract_tar(archive, dest_dir)
    return plugin_root(dest_dir, label=archive.name)


def extract_tarball(tar_path: Path, dest_dir: Path) -> Path:
    """Unpack *tar_path* into *dest_dir* and return its single root directory.

    See :func:`_extract_tar` for the caps and the refusals. Exactly one
    top-level directory, or nothing is installed: a GitHub codeload tarball
    is always ``<repo>-<ref>/...`` and that root is what the manifest is read
    from; a tarball with two of them is not a plugin whose root can be
    guessed.
    """
    _extract_tar(tar_path, dest_dir)
    roots = [p for p in sorted(dest_dir.iterdir()) if p.is_dir()]
    if len(roots) != 1:
        raise SourceRefused(
            "A plugin tarball must hold exactly one top-level directory.",
            reason="layout",
            hint=(
                f"{tar_path.name} unpacked to {len(roots)}: "
                f"{', '.join(p.name for p in roots) or '(none)'}"
            ),
        )
    return roots[0]
