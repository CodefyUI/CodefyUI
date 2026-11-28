"""Which files under the data root a node may write to (#224), which name a
route may take from a client (#483), and which names a file can be stored
under at all (#520).

Every node that turns a graph parameter into a filesystem write shares one
rule, and it lives here so there is exactly one copy of it. Before #224
there were three: ``core.checkpoints.resolve_checkpoint_path``,
``nodes/io/model_saver_node.py`` and ``nodes/io/image_writer_node.py`` each
open-coded "resolve, then require ``MODELS_DIR.parent``", which meant three
places to fix and three places to forget. The routes that take a file name
from a client had the same problem with a narrower rule, "this name, inside
this one directory", spelled out eight times across ``app/api``; that rule
is :func:`resolve_under` (#483). It is not the node rule: several of those
directories (custom nodes, presets, examples) are outside the data root.
What a stored file may be CALLED is a third rule, :func:`check_file_name`
(#520), explained where it is defined. Everything below is about the node
rule.

The rule
--------
1. A relative path is taken as relative to the caller's *base* directory
   (``MODELS_DIR`` for checkpoints and saved models, ``<data>/output`` for
   written images) -- the caller passes it, because the defaults differ.
2. The resolved result must stay under the **data root**,
   ``MODELS_DIR.parent``. Unchanged: this is what has always kept a graph
   parameter from writing to an arbitrary place on the machine.
3. The resolved result must not be one of :func:`protected_paths` --
   CodefyUI's own storage, which is under the data root but is engine state
   rather than anything a node produces.

Rule 3 is what #224 adds. Rules 1-2 alone let a graph parameter name the
run database: with the default ``cdui start`` and no ``--project``,
``PROJECT_DIR`` is ``None``, the project-mode derivation in ``config.py``
never runs, and ``MODELS_DIR`` falls back to ``backend/data/models`` --
whose parent is the directory holding ``codefyui.db``. So
``path="../codefyui.db"`` on a ``CheckpointSaver`` or a ``ModelSaver``
resolved to the live database and a training run wrote a ``.pt`` payload
straight over it. No mislabelled artifact row and no plugin required --
just a path typed into a node parameter.

The issue this comes from argued the installed layout was narrower than
dev because ``MODELS_DIR`` is ``<project>/assets/models``. That is true in
project mode and only in project mode, which is not the default.

``ImageWriter`` is here for consistency, not because it was reachable the
same way: it forces the file extension to match its ``format`` parameter,
so ``../codefyui.db`` was rewritten to ``codefyui.png`` and written BESIDE
the database rather than over it. What it could do was overwrite any file
under the data root ending in an image extension, which is the same
over-broad containment rule and reason enough to share one definition of
it. Both writers that rewrite an extension re-validate afterwards, so the
path written is the path checked -- ``DB_PATH`` is env-overridable, and a
database named ``store.safetensors`` would otherwise be reachable through
exactly that rewrite.

What is protected, and what deliberately is not
-----------------------------------------------
:func:`protected_paths` names the SQLite database and its three possible
sidecars (``-wal``, ``-shm``, ``-journal`` -- ``core.db`` runs in WAL mode,
where truncating the ``-wal`` corrupts the database just as effectively as
truncating the main file). All four are derived from ``settings.DB_PATH``
at call time rather than hardcoded, so an installation that moves the
database keeps the protection.

``GRAPHS_DIR`` was considered and rejected. In project mode it already sits
outside the data root, so protecting it would change nothing there; in
default mode it is ``<data>/graphs``, which a node writing an image into it
would indeed clobber. But it is a DIRECTORY whose position relative to the
data root is configuration-dependent -- several tests already point
``GRAPHS_DIR`` at the same directory they use as the data root, and a
protected entry that can be configured to equal the root would deny every
legitimate write. ``DB_PATH`` is a file and can never degenerate that way.
Widening to directories wants an explicit containment invariant first.

Case folding, and why there is none here
----------------------------------------
``../CODEFYUI.DB-WAL`` names the same file as ``../codefyui.db-wal`` on
Windows and a different one on POSIX, and this module does nothing about
that -- because ``pathlib`` already does. Comparison and ``is_relative_to``
run on the platform flavour, and ``PureWindowsPath`` compares
case-insensitively. ``Path.resolve()`` is NOT enough on its own: it
canonicalises the case of components that exist on disk but falls back to
lexical normalisation for ones that do not, and the ``-wal`` sidecar is
absent whenever the database is closed. An earlier revision of this module
folded case explicitly through ``os.path.normcase``; mutation-testing the
guard showed removing that layer changed no outcome, because the comparison
underneath was already doing it. ``test_a_case_differing_spelling_of_the_
database_is_refused`` pins the behaviour rather than the mechanism, so this
stays correct if the mechanism ever needs to come back.
"""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
from typing import Any

from ..config import settings

#: Suffixes SQLite appends to the database filename for its journals. WAL
#: mode (``core.db`` sets ``PRAGMA journal_mode=WAL``) uses the first two;
#: ``-journal`` is the rollback-journal name any non-WAL fallback would use.
_DB_SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")


def data_root() -> Path:
    """The directory a node's writes must stay inside.

    Read from ``settings`` on every call, never cached: tests monkeypatch
    ``MODELS_DIR``, and project mode repoints it during settings validation.
    """
    return settings.MODELS_DIR.parent.resolve()


def protected_paths() -> tuple[Path, ...]:
    """Files under the data root that no node may write to or delete.

    CodefyUI's own storage. See the module docstring for why this is the
    database and its sidecars specifically, and why it holds in both
    directions rather than only on the delete side.
    """
    db = settings.DB_PATH.resolve()
    return (db, *(db.with_name(db.name + s) for s in _DB_SIDECAR_SUFFIXES))


def is_protected(path: Path) -> bool:
    """True when *path* is part of CodefyUI's own storage.

    *path* must already be absolute and resolved. ``is_relative_to`` rather
    than ``==`` so the check keeps working if anything directory-shaped is
    ever added to :func:`protected_paths`; for a plain file the two agree.
    """
    return any(path.is_relative_to(reserved) for reserved in protected_paths())


def working_dir_file(path: Path) -> Path | None:
    """*path* when an exported script should read it from the working directory.

    Only while ``settings.PREFER_WORKING_DIR`` is on (an exported script), and
    only for a relative *path* that names a file there. The readers ask this
    before their upload store, so a testcase file beside the script wins over
    an upload of the same name. ``None`` leaves the usual resolution alone.
    """
    if not settings.PREFER_WORKING_DIR or path.is_absolute():
        return None
    return path if (Path.cwd() / path).is_file() else None


def resolve_data_path(path: str | Path, *, base: Path) -> Path:
    """Absolute, validated destination for a node's file write.

    *base* is what a relative *path* is taken as relative to. Raises
    ``ValueError`` with a message meant for the user's node error panel:
    one for leaving the data root, a different one for naming CodefyUI's
    own storage, because those are different mistakes with different fixes.
    """
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = base / resolved
    resolved = resolved.resolve()

    if not resolved.is_relative_to(data_root()):
        raise ValueError("Output path must be within the project data directory")
    if is_protected(resolved):
        raise ValueError(
            "Output path is part of CodefyUI's own storage (the run "
            f"database) and cannot be written by a node: {resolved}"
        )
    return resolved


def resolve_under(directory: Path | str, name: str, *,
                  direct_child: bool = False) -> Path | None:
    """*name* resolved inside *directory*, or None when it cannot be one.

    The routes' rule for a file name a client supplied (#483). Each route
    turns None into its own answer -- a 400 with its own detail, or a 404 --
    so the rule is written once and every answer stays what it was.
    Resolve-then-compare rather than a check on the string: ``..`` has
    several spellings over the wire, and a symlink is not one of them at all.
    The comparison is ``Path.is_relative_to``, never ``str.startswith``,
    which would put ``/repo/examples-evil`` inside ``/repo/examples``.

    None covers every way *name* can fail to be such a path:

    - It is not a string. A JSON body can hand a route anything, and
      ``directory / 5`` raises ``TypeError``.
    - It holds a NUL (``%00`` in a URL, ``\\u0000`` in JSON, the raw byte in a
      hand-built multipart filename), which no filesystem stores. Refused
      before ``resolve`` because ``resolve`` does not refuse it everywhere:
      it raises ``ValueError`` on POSIX and on Windows up to Python 3.12,
      but on Windows from 3.13 ``ntpath.realpath`` hands the path back
      unchanged (gh-106242) and the NUL fails only at the write.
    - ``resolve`` refuses it: ``OSError`` for a path the operating system
      will not look up, ``ValueError`` for one it cannot encode. Either one
      escaping turns the refusal into a 500 with a traceback in the log, for
      anyone who can reach the port -- several of these routes are open
      GETs.
    - It resolves outside *directory*.

    *direct_child* also refuses a nested path and *directory* itself:
    ``target.parent == base`` is the containment check and both refusals in
    one comparison. Presets need it, because the registry globs one flat
    directory. Media and model downloads must not have it, because they
    serve nested names by design. Without it an empty name resolves to
    *directory* itself, and the route's own "is it a file" check answers
    for that.

    *directory* may be a string: plugin code, which the AST gate keeps from
    importing ``pathlib``, calls this too (the eval pack's image paths).
    """
    if not isinstance(name, str) or "\x00" in name:
        return None
    try:
        base = Path(directory).resolve()
        target = (base / name).resolve()
    except (OSError, ValueError):
        return None
    if direct_child:
        return target if target.parent == base else None
    return target if target.is_relative_to(base) else None


# ── which names a file can be stored under (#520) ───────────────────────

#: What makes a name a PATH rather than a filename: both separators and the
#: colon, on every platform. ``WindowsPath`` honours the backslash and
#: ``PosixPath`` does not, so a rule that asked the host which one to care
#: about would be a rule CI (Linux) cannot check on behalf of the users
#: (Windows). The colon does two jobs of its own on Windows: after one
#: letter it is a drive, which turned the upload ``a:b.csv`` into ``b.csv``;
#: after a longer prefix it names an NTFS alternate data stream, so
#: ``run 12:30.csv`` was written into a stream of a zero-byte file
#: ``run 12`` that no list shows.
_SEPARATOR_CHARACTERS = "/\\:"

#: The rest of what Windows refuses anywhere in a file name. There the write
#: itself fails (every upload route answered 500); on Linux and macOS it
#: succeeds, and the file then cannot be cloned, copied or synced onto
#: Windows.
_RESERVED_CHARACTERS = '<>"|?*'

#: The digits Windows reads in a COM or LPT device name: the superscripts too.
_DEVICE_DIGITS = ("123456789\N{SUPERSCRIPT ONE}\N{SUPERSCRIPT TWO}"
                  "\N{SUPERSCRIPT THREE}")

#: Names Windows resolves to a DEVICE rather than a file, whatever extension
#: follows them: ``com1.json`` opens the serial port, and before Windows 11
#: ``nul.csv`` swallowed whatever was written to it. The set is the one
#: ``ntpath.isreserved`` (Python 3.13) holds, which covers every Windows
#: version: the two console names, and COM/LPT with superscript digits.
#: Lowercase, because the name is lowercased before it is looked up here.
_WINDOWS_DEVICE_NAMES = frozenset(
    {"con", "prn", "aux", "nul", "conin$", "conout$"}
    | {f"com{digit}" for digit in _DEVICE_DIGITS}
    | {f"lpt{digit}" for digit in _DEVICE_DIGITS}
)

#: The longest name a file can be stored under. ext4 and the other Linux file
#: systems count UTF-8 bytes, NTFS counts UTF-16 code units, and a name within
#: 255 bytes is within 255 units, so the stored-name rule measures bytes and
#: holds on every server. Past it the write failed and every upload route
#: answered 500; a name of 90 Chinese characters (270 bytes) stores on NTFS
#: and not on ext4.
_NAME_LIMIT = 255

#: Whether a lookup refuses the characters Windows cannot store, beyond the
#: control characters every server refuses. On a Windows server such a name
#: addresses something other than the file it spells: ``a:b.csv`` a drive,
#: ``run 12:30.csv`` a stream of ``run 12``, ``x\b.csv`` a file inside ``x``.
#: On Linux and macOS it is an ordinary name a stored file can have --
#: uploaded before #520, written by a node such as ModelSaver, placed there by
#: hand -- and :func:`resolve_under` keeps the lookup inside its directory
#: anyway. A module constant so tests can take either branch on any host.
_LOOKUP_REFUSES_WINDOWS_CHARACTERS = os.name == "nt"

_RENAME = "Rename the file and try again."


class UnstorableName(ValueError):
    """Why no file can be stored under a name on every OS CodefyUI runs on.

    One refusal, read two ways. ``str()`` is an English sentence naming what
    is wrong: the upload, download, delete and toggle routes answer it as
    their ``detail``, and the editor shows it as written. ``code`` and
    ``fields`` are the same refusal for a client that writes its own
    sentence in the user's language: ``routes_presets`` answers
    ``{"detail": {"code": ..., **fields}}`` (#476) and the toolbar translates
    it.
    """

    def __init__(self, code: str, message: str, **fields: Any) -> None:
        super().__init__(message)
        self.code = code
        self.fields = fields


def _character_refusal(character: str) -> UnstorableName | None:
    """The refusal of one character of a name, or None when it may stay."""
    codepoint = ord(character)
    if codepoint < 32 or codepoint == 127:
        # Invisible, so the codepoint is the only way to say which one.
        return UnstorableName(
            "name_control_character",
            f"File names cannot contain the control character "
            f"U+{codepoint:04X}. {_RENAME}",
            codepoint=codepoint,
        )
    if character in _SEPARATOR_CHARACTERS:
        code = "name_separator"
    elif character in _RESERVED_CHARACTERS:
        code = "name_reserved_character"
    else:
        return None
    return UnstorableName(
        code,
        f"File names cannot contain '{character}', which Windows does not "
        f"allow. {_RENAME}",
        character=character,
    )


def _utf8_size(name: str) -> int:
    """*name*'s length in UTF-8 bytes. A lone surrogate, which a JSON string
    can carry, is counted rather than raising."""
    return len(name.encode("utf-8", "surrogatepass"))


def _too_long(size: int) -> UnstorableName:
    """The refusal of a name *size* bytes long."""
    return UnstorableName(
        "name_too_long",
        f"File names can be at most {_NAME_LIMIT} bytes long, and this one is "
        f"{size} (a Chinese character takes 3 bytes). Shorten it and try "
        f"again.",
        limit=_NAME_LIMIT,
    )


def _check_characters(name: str) -> None:
    """Raise the refusal of the first character of *name* that no file name
    may hold."""
    for character in name:
        refusal = _character_refusal(character)
        if refusal is not None:
            raise refusal


def check_file_name(name: str, *, stored_as: str | None = None) -> None:
    """Raise :class:`UnstorableName` unless a file can be stored under *name*
    on every OS (#520).

    The rule for a name a file is about to be CREATED under: an upload, a
    preset. It is the rule #476 wrote for presets, moved here so that the
    upload routes, which had none, share it. It is the same on every OS on
    purpose: a name Linux accepts and Windows does not makes a project that
    cannot move between them, and in project mode uploaded images land in
    the project directory, which Windows machines clone too.

    *stored_as* is the file name really written, when the caller derives one
    from *name*: a preset called ``My Block`` is stored as ``my_block.json``.
    The characters are checked in *name*, so a refusal points at one the
    user typed; the length and the device name in the file written, which is
    what the file system holds.

    Refused, in this order, so that the problem reported is the first one:

    - an empty or blank name;
    - a separator or colon, a control character, or a character Windows
      reserves;
    - a name over 255 bytes of UTF-8;
    - a name made only of dots: ``.`` and ``..`` are directories, and
      Windows drops trailing dots, which leaves ``...`` no name at all;
    - a Windows device name before the first dot, spaces before the dot
      included (``con``, ``com1.csv``, ``nul .txt``).

    A trailing dot or space is not refused, although Windows drops it: every
    upload route's extension check refuses such a name already, and a
    preset's file always ends in ``.json``.
    """
    stored = name if stored_as is None else stored_as
    if not name.strip():
        raise UnstorableName("name_empty", "The file name is empty.")
    _check_characters(name)
    size = _utf8_size(stored)
    if size > _NAME_LIMIT:
        raise _too_long(size)
    if set(name.strip()) == {"."}:
        raise UnstorableName(
            "name_dot_segment",
            f"A file name cannot be made only of dots. {_RENAME}")
    # Windows resolves a device name from the part before the FIRST dot, and
    # drops the spaces in front of that dot.
    device = stored.partition(".")[0].rstrip(" ").lower()
    if device in _WINDOWS_DEVICE_NAMES:
        raise UnstorableName(
            "name_reserved_device",
            f"'{device}' is a name Windows keeps for a device, so no file "
            f"can be called that. {_RENAME}",
            reserved=device,
        )


def check_lookup_name(name: object) -> None:
    """Raise :class:`UnstorableName` for a name no file on THIS server can
    have, before a route looks one up by it (#520).

    Looser than :func:`check_file_name` on purpose: a lookup must keep
    reaching every file that is there, whatever put it there.

    - ``/`` separates the parts of a nested name: a model saved into
      ``runs/exp1/`` is downloaded by that path.
    - A control character is refused on every server.
    - The rest of what Windows cannot store is refused on a Windows server
      only (:data:`_LOOKUP_REFUSES_WINDOWS_CHARACTERS`).

    No length is refused. File systems measure a name differently -- ext4 in
    UTF-8 bytes, NTFS, HFS+ and APFS in characters or UTF-16 units -- so any
    one limit here would refuse a file some volume really holds, and a name
    too long for the volume in use is answered by :func:`lookup_exists`.
    An empty, dots-only or device name is not refused either: the routes'
    own checks and :func:`resolve_under` answer those, and ``....`` is an
    ordinary directory name on Linux. A *name* that is not a string is left
    alone: :func:`resolve_under` refuses it, as the "Invalid filename" it
    always was (#483).
    """
    if not isinstance(name, str):
        return
    for character in name:
        if character == "/":
            continue
        refusal = _character_refusal(character)
        if refusal is not None and (
                _LOOKUP_REFUSES_WINDOWS_CHARACTERS
                or refusal.code == "name_control_character"):
            raise refusal


def lookup_exists(path: Path) -> bool:
    """Whether the file a lookup names is there; False when the OS will not
    say (#520).

    ``Path.exists`` raises, instead of answering False, for an error it does
    not expect. On Python 3.10-3.12 that includes ENAMETOOLONG, a name part
    longer than the volume holds, so such a lookup answered 500. No file can
    be there under that name, so "not found" is the true answer, and it is
    the answer whatever the volume counts in.
    """
    try:
        return path.exists()
    except OSError:
        return False


def upload_file_name(filename: str) -> str:
    """The name an uploaded file is stored under, or :class:`UnstorableName`.

    The part after the last ``/``: a browser never sends one, and a name
    that arrives with one (``../../evil.csv``) is a path whose last part is
    the name. ``PurePosixPath`` rather than ``Path`` on purpose: a
    ``WindowsPath`` also cut at a backslash and after a drive letter, so on
    a Windows server ``a:b.csv`` and ``x\\b.csv`` were stored as ``b.csv``,
    over whatever had that name. Here those characters stay in the name and
    :func:`check_file_name` refuses them, the same on every OS.
    """
    name = PurePosixPath(filename).name
    check_file_name(name)
    return name


# ── the bundled samples (round 6, H0) ───────────────────────────────────

#: How a graph parameter names a sample that ships with the install.
BUNDLED_SAMPLES_PREFIX = "data/samples/"

#: ``backend/`` -- this file is ``backend/app/core/``. The bundled samples
#: live in ``backend/data/samples`` whatever directory the server runs from.
_BACKEND_DIR = Path(__file__).resolve().parents[2]


def bundled_samples_dir() -> Path:
    """The install's ``data/samples`` folder."""
    return _BACKEND_DIR / "data" / "samples"


def bundled_sample_relative(path_str: str) -> str | None:
    """*path_str* normalised to ``data/samples/...`` when it names a bundled
    sample, else None.

    It names one when it is relative, starts with ``data/samples/`` once
    backslashes are read as separators (a graph saved on Windows), and no
    component is ``..`` -- ``data/samples/../../x`` wears the prefix and
    points anywhere.
    """
    if not isinstance(path_str, str):
        return None
    normalised = path_str.strip().replace("\\", "/")
    if not normalised.startswith(BUNDLED_SAMPLES_PREFIX):
        return None
    if PurePosixPath(normalised).is_absolute() or Path(normalised).is_absolute():
        return None
    if ".." in PurePosixPath(normalised).parts:
        return None
    return normalised


def bundled_sample_candidates(path_str: str) -> list[Path] | None:
    """Where a ``data/samples/...`` path is looked for, in order, or None
    when *path_str* is not such a path.

    1. The open project (project mode only): a file the user put at that
       path in their project wins over the bundled one -- unless it resolves
       outside the project (a symbolic link), when it is left out.
    2. The working directory: an exported script run next to its own
       ``data/samples`` folder, and the server's old reading (it runs from
       ``backend/``).
    3. The install's ``backend/`` folder, where the samples ship.
    """
    relative = bundled_sample_relative(path_str)
    if relative is None:
        return None
    candidates: list[Path] = []
    if settings.PROJECT_DIR is not None:
        project = Path(settings.PROJECT_DIR).resolve()
        own = project / relative
        # Only when it resolves inside the project: a cloned project holding
        # ``data/samples/iris.csv -> /anything`` must not read a file outside
        # it while looking like the bundled sample. Skipped, not refused --
        # the install's copy is the next candidate.
        try:
            inside = own.resolve().is_relative_to(project)
        except (OSError, RuntimeError):
            inside = False
        if inside:
            candidates.append(own)
    candidates.append(Path.cwd() / relative)
    candidates.append(_BACKEND_DIR / relative)
    seen: list[Path] = []
    for candidate in candidates:
        if candidate not in seen:
            seen.append(candidate)
    return seen


def resolve_bundled_sample(path_str: str) -> Path | None:
    """The file or folder a ``data/samples/...`` path names, or None when
    *path_str* is not such a path.

    The first candidate of :func:`bundled_sample_candidates` that exists;
    when none does, the install location, which is the path a "not found"
    error should name alongside the others (:func:`not_found_message`).
    The one rule every reader node shares, so a sample added later is found
    by all of them in every mode -- before it, ``CSVReader`` exempted
    ``data/samples/iris.csv`` alone and every digits example failed in a
    project.
    """
    candidates = bundled_sample_candidates(path_str)
    if candidates is None:
        return None
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]


def bundled_sample_names() -> list[str]:
    """Every bundled sample as a parameter would spell it, sorted: the files
    directly in ``data/samples`` and its folders (``data/samples/rag``),
    then the files one level down (``data/samples/mix/facts.txt``)."""
    root = bundled_samples_dir()
    if not root.is_dir():
        return []
    names: list[str] = []
    for entry in sorted(root.iterdir()):
        if entry.name.startswith("."):
            continue
        names.append(BUNDLED_SAMPLES_PREFIX + entry.name)
        if entry.is_dir():
            for child in sorted(entry.iterdir()):
                if child.is_file() and not child.name.startswith("."):
                    names.append(f"{BUNDLED_SAMPLES_PREFIX}{entry.name}/{child.name}")
    return names


def _looks_like_sample(path_str: str) -> bool:
    """Whether a missing *path_str* was probably meant as a bundled sample:
    it has the prefix, mentions a ``samples`` folder, or its file name is
    one a sample has (a model that guessed ``digits.csv``)."""
    normalised = str(path_str).strip().replace("\\", "/")
    if normalised.startswith(BUNDLED_SAMPLES_PREFIX):
        return True
    parts = PurePosixPath(normalised).parts
    if "samples" in parts:
        return True
    name = PurePosixPath(normalised).name
    return bool(name) and any(PurePosixPath(n).name == name for n in bundled_sample_names())


def missing_path_hint(path_str: str, resolved: Path) -> str:
    """What a reader node's "not found" error adds after its own sentence:
    every place it looked, and -- when *path_str* looks like a bundled
    sample -- the samples that do exist, spelled the way the parameter
    takes them. Starts with a space, so it is appended as is.

    *resolved* is where the node's own rule ended up. For a ``data/samples``
    path that is the last of several candidates, all of which are named.
    """
    candidates = bundled_sample_candidates(path_str) or [resolved]
    hint = " Looked in: " + ", ".join(str(c) for c in candidates) + "."
    if _looks_like_sample(path_str):
        names = bundled_sample_names()
        if names:
            hint += (" Bundled samples: " + ", ".join(names)
                     + ". Use one of these paths exactly.")
    return hint


def not_found_message(node: str, path_str: str, resolved: Path, *,
                      what: str = "file") -> str:
    """``<node>: <what> not found: '<path>'.`` plus :func:`missing_path_hint`."""
    return (f"{node}: {what} not found: {path_str!r}."
            + missing_path_hint(path_str, resolved))


# ── the rest of what the install bundles (round 6, H0b) ─────────────────
#
# ``backend/data`` ships two more things the examples read: an image
# (``images/test_digit.png``) and MNIST (``MNIST/raw``). The rule is H0's:
# the project's copy wins, else the bundled one, read only, else today's
# behaviour (an upload store miss, a download into the project).

#: Every file the install bundles under ``backend/data``, one POSIX path per
#: line relative to ``backend/`` (``data/images/test_digit.png``). Checked in,
#: so a packaged install (no git) knows the list too; a test compares it with
#: ``git ls-files backend/data`` wherever git is available.
BUNDLED_MANIFEST = "bundled-files.txt"


def bundled_data_dir() -> Path:
    """The install's ``backend/data``."""
    return _BACKEND_DIR / "data"


def bundled_files() -> list[str]:
    """The manifest's entries: ``data/...`` paths relative to ``backend/``."""
    try:
        text = (bundled_data_dir() / BUNDLED_MANIFEST).read_text(encoding="utf-8")
    except OSError:
        return []
    return [line.strip() for line in text.splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def _relative_down(path_str: Any) -> PurePosixPath | None:
    """*path_str* as a relative POSIX path that only goes downwards, else None."""
    if not isinstance(path_str, str) or not path_str.strip():
        return None
    rel = PurePosixPath(path_str.strip().replace("\\", "/"))
    if rel.is_absolute() or Path(str(rel)).is_absolute() or ".." in rel.parts:
        return None
    return rel


def bundled_image(path_str: Any) -> Path | None:
    """The bundled image a relative image path names (``test_digit.png``,
    read from ``backend/data/images``), or None when the install has no
    such file. Readers ask this only after their own image store missed."""
    rel = _relative_down(path_str)
    if rel is None:
        return None
    # Only what the install ships (the manifest): in flat mode this folder is
    # also the upload store, and an upload must not turn up in a project as
    # if it were bundled.
    if f"data/images/{rel.as_posix()}" not in bundled_files():
        return None
    candidate = bundled_data_dir() / "images" / Path(*rel.parts)
    return candidate if candidate.is_file() else None


def bundled_image_names() -> list[str]:
    """The bundled images, as an image path names them (``test_digit.png``)."""
    prefix = "data/images/"
    return [f[len(prefix):] for f in bundled_files()
            if f.startswith(prefix) and (bundled_data_dir() / f[len("data/"):]).is_file()]


def bundled_dataset_names() -> set[str]:
    """The torchvision datasets the install ships (``MNIST``): the first
    folder of every manifest entry under ``data/`` that is not one of the
    install's own folders. A dataset downloaded into ``backend/data`` by a
    flat-mode run is not bundled."""
    own = {"samples", "images", "files", "graphs", "presets", "models"}
    names = set()
    for entry in bundled_files():
        parts = entry.split("/")
        if len(parts) > 2 and parts[0] == "data" and parts[1] not in own:
            names.add(parts[1])
    return names


def bundled_dataset_root() -> Path:
    """Where the bundled torchvision datasets live (``backend/data``)."""
    return bundled_data_dir()
