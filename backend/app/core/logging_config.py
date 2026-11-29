"""Centralized logging configuration for CodefyUI."""

import json
import logging
import logging.handlers
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote

#: What replaces a secret in a log line.
REDACTED = "[REDACTED]"
# A value that is already the placeholder is left alone, so redacting twice
# gives what redacting once gave: the filter runs once per handler, on a
# record the handlers share.
_NOT_DONE = r"(?!\[REDACTED\])"

# Each rule keeps what names the secret and replaces the value: a log line
# says THAT a key was sent, never the key.
#
# Headers whose value is one token (``x-api-key: <v>``).
_TOKEN_HEADERS = r"x-api-key|api-key|x-goog-api-key|x-codefyui-token"
# Headers whose value has parts (``Cookie: a=1; b=2``, ``Authorization:
# Digest username="u", response="r"``): the whole value goes, not its first
# part. The auth scheme word is kept.
_WHOLE_HEADERS = r"proxy-authorization|authorization|set-cookie|cookie"
# The scheme word of an ``Authorization`` value, kept.
_SCHEMES = r"(?:bearer|basic|digest|token|negotiate|ntlm)\s+"
# Query parameter names, matched after percent-decoding (``%6bey`` is key).
_SECRET_QUERY = re.compile(
    r"api[_-]?key|key|access[_-]?token|refresh[_-]?token|id[_-]?token|token|"
    r"secret|client[_-]?secret|password|passwd|code|sig|signature|"
    r"x-amz-signature|x-amz-credential|x-amz-security-token", re.IGNORECASE)
# Field names in a serialised object (``{"access_token": "<v>"}``). Narrower
# than the query names: ``"key"`` and ``"code"`` are ordinary JSON fields
# here (a state-dict key, an error code).
_SECRET_FIELDS = (r"api[_-]?key|access[_-]?token|refresh[_-]?token|"
                  r"id[_-]?token|session[_-]?token|token|client[_-]?secret|"
                  r"secret|password|passwd|authorization")
# A quoted value: up to the closing quote, a backslash escape skipped.
_QUOTED = r"(?:\\.|(?!(?P=q))[^\\\r\n])*"


def _redact_query(match: re.Match[str]) -> str:
    name = match.group(2)
    if _SECRET_QUERY.fullmatch(unquote(name)):
        return f"{match.group(1)}{name}={REDACTED}"
    return match.group(0)


_REDACTIONS: tuple[tuple[str, re.Pattern[str], Any], ...] = (
    # ``'authorization': 'Digest ...'``, ``"cookie": "a=1; b=2"``.
    ("quoted header", re.compile(
        rf"((?:{_WHOLE_HEADERS}|{_TOKEN_HEADERS})[\"']?\s*[:=]\s*)"
        rf"(?P<q>[\"']){_NOT_DONE}{_QUOTED}(?P=q)", re.IGNORECASE),
     rf"\1\g<q>{REDACTED}\g<q>"),
    # ``Authorization: Bearer <v>``, ``Cookie: a=1; b=2``: to the end of the
    # line.
    ("header", re.compile(
        rf"((?:{_WHOLE_HEADERS})\s*[:=]\s*(?:{_SCHEMES})?)"
        rf"(?!(?:{_SCHEMES})?\[REDACTED\])[^\s\"'][^\r\n]*",
        re.IGNORECASE),
     rf"\1{REDACTED}"),
    # ``x-api-key: <v>``.
    ("token header", re.compile(
        rf"((?:{_TOKEN_HEADERS})\s*[:=]\s*){_NOT_DONE}[^\s\"',;}}\]]+",
        re.IGNORECASE),
     rf"\1{REDACTED}"),
    # ``{"access_token": "<v>"}``, ``{'client_secret': '<v>'}``.
    ("field", re.compile(
        rf"([\"'](?:{_SECRET_FIELDS})[\"']\s*:\s*)"
        rf"(?P<q>[\"']){_NOT_DONE}{_QUOTED}(?P=q)", re.IGNORECASE),
     rf"\1\g<q>{REDACTED}\g<q>"),
    # ``scheme://user:pass@host`` and ``scheme://token@host``. Anchored on
    # the literal ``://``, so a long run of scheme characters (a logged
    # base64 or hex blob) yields no candidate at all and the scan stays
    # linear, whatever precedes the scheme. Userinfo ends at the first
    # ``/``, ``?`` or ``#``: an ``@`` in a query is not one.
    ("userinfo", re.compile(rf"(://){_NOT_DONE}[^/?#\s@\"'<>]+@"),
     rf"\1{REDACTED}@"),
    # ``?key=<v>``, ``&access%5Ftoken=<v>``.
    ("query", re.compile(r"([?&;])([^=&;?#\s\"'<>]{1,64})=(?!\[REDACTED\])"
                         r"[^&\s#\"'<>]+"),
     _redact_query),
    # Provider key shapes wherever they appear.
    ("provider key", re.compile(
        r"\b(?:sk-[A-Za-z0-9_-]{16,}|cdui_[A-Za-z0-9_-]{20,}|"
        r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
        r"xox[abposr]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|"
        r"AIza[0-9A-Za-z_-]{35})"), REDACTED),
)


def redact(text: str) -> str:
    """*text* with every secret this module recognises replaced.

    Idempotent: ``redact(redact(x)) == redact(x)``."""
    for _name, pattern, replacement in _REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


_SCALARS = (int, float, bool, type(None))


def _redact_arg(value: Any) -> Any:
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, _SCALARS):
        return value
    text = str(value)
    cleaned = redact(text)
    return value if cleaned == text else cleaned


class RedactingFilter(logging.Filter):
    """Redacts the message, its exception text and its stack of a record.

    On the handlers, not on a logger: a handler filter sees every record
    that reaches the handler, the ones that propagated from a third-party
    logger (httpx writes each request's full URL at INFO) included.

    The record is rewritten in place, so every handler after this one
    writes the redacted text too, and it keeps its shape: the template is
    redacted and each argument is redacted on its own, so a formatter that
    reads ``args`` (uvicorn's ``AccessFormatter`` unpacks five of them)
    still finds them. Only when a secret spans the template and an argument
    (``"Authorization: %s" % ("Bearer x",)``) is the record flattened to
    its redacted text with no arguments.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 -- a bad format string still logs
            message = None
        if message is None:
            record.msg, record.args = redact(str(record.msg)), None
        elif redact(message) != message:
            self._redact_message(record, message)
        if record.exc_info and record.exc_info[0] and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
        if record.stack_info:
            record.stack_info = redact(record.stack_info)
        return True

    @staticmethod
    def _redact_message(record: logging.LogRecord, message: str) -> None:
        args = record.args
        msg = redact(record.msg) if isinstance(record.msg, str) else record.msg
        if isinstance(args, tuple):
            args = tuple(_redact_arg(a) for a in args)
        elif isinstance(args, Mapping):
            args = {k: _redact_arg(v) for k, v in args.items()}
        try:
            text = str(msg) % args if args else str(msg)
        except Exception:  # noqa: BLE001 -- a changed type broke the format
            text = None
        if text is not None and redact(text) == text:
            record.msg, record.args = msg, args
        else:
            record.msg, record.args = redact(message), None


def _add_filter(handler: logging.Handler) -> None:
    if not any(isinstance(f, RedactingFilter) for f in handler.filters):
        handler.addFilter(RedactingFilter())


class JsonFormatter(logging.Formatter):
    """Structured JSON log formatter."""

    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "name": record.name,
            "message": record.getMessage(),
        }
        if record.exc_text:  # set, and redacted, by RedactingFilter
            log_data["exception"] = record.exc_text
        elif record.exc_info and record.exc_info[0]:
            log_data["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_data)


def setup_logging(
    level: str = "INFO",
    log_dir: Path | str | None = None,
    json_format: bool = False,
) -> None:
    """Configure the root logger for CodefyUI.

    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_dir: If set, also write to a rotating file in this directory.
        json_format: Use structured JSON output instead of plain text.
    """
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Remove existing handlers to avoid duplicates on reload
    root.handlers.clear()

    if json_format:
        formatter = JsonFormatter()
    else:
        formatter = logging.Formatter(
            fmt="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )

    # Stream handler (stderr)
    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(formatter)
    root.addHandler(stream_handler)

    # Optional rotating file handler
    if log_dir:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_path / "codefyui.log",
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    for handler in root.handlers:
        _add_filter(handler)
    # uvicorn's loggers keep handlers of their own and do not propagate.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        for handler in logging.getLogger(name).handlers:
            _add_filter(handler)

    # Quiet noisy third-party loggers
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
