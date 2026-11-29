"""Centralized logging configuration for CodefyUI."""

import json
import logging
import logging.handlers
import re
import sys
from pathlib import Path

#: What replaces a secret in a log line.
REDACTED = "[REDACTED]"

# Each pattern keeps what names the secret (group 1) and replaces the value.
# Header names, query names, URL userinfo and the token shapes providers
# issue: a log line says THAT a key was sent, never the key.
_SECRET_HEADERS = (r"authorization|proxy-authorization|x-api-key|api-key|"
                   r"x-goog-api-key|x-codefyui-token|cookie|set-cookie")
_SECRET_QUERY = (r"api[_-]?key|key|access[_-]?token|refresh[_-]?token|"
                 r"id[_-]?token|token|secret|client[_-]?secret|password|"
                 r"passwd|code|sig|signature|x-amz-signature|"
                 r"x-amz-credential|x-amz-security-token")
_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    # ``Authorization: Bearer <v>``, ``'x-api-key': '<v>'``, ``cookie=<v>``.
    (re.compile(rf"((?:{_SECRET_HEADERS})[\"']?\s*[:=]\s*[\"']?"
                r"(?:(?:bearer|basic|token)\s+)?)[^\s\"',;}\]]+",
                re.IGNORECASE), rf"\1{REDACTED}"),
    # ``scheme://user:pass@host`` and ``scheme://token@host``. The lookbehind
    # makes a scheme start only at the start of its run of scheme characters:
    # without it the scan restarts at every character of a long run (a logged
    # base64 or hex blob) and costs quadratic time on the logging thread.
    (re.compile(r"(?<![a-z0-9+.-])([a-z][a-z0-9+.-]*://)[^/\s@\"'<>]+@",
                re.IGNORECASE),
     rf"\1{REDACTED}@"),
    # ``?key=<v>``, ``&access_token=<v>``.
    (re.compile(rf"([?&;](?:{_SECRET_QUERY})=)[^&\s#\"'<>]+", re.IGNORECASE),
     rf"\1{REDACTED}"),
    # Provider key shapes wherever they appear.
    (re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|cdui_[A-Za-z0-9_-]{20,}|"
                r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
                r"xox[abposr]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|"
                r"AIza[0-9A-Za-z_-]{35})"), REDACTED),
)


def redact(text: str) -> str:
    """*text* with every secret this module recognises replaced."""
    for pattern, replacement in _REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


class RedactingFilter(logging.Filter):
    """Redacts the message, its exception text and its stack of a record.

    On the handlers, not on a logger: a handler filter sees every record
    that reaches the handler, the ones that propagated from a third-party
    logger (httpx writes each request's full URL at INFO) included.
    The record is rewritten in place (``msg`` formatted, ``args`` dropped),
    so every handler after this one writes the redacted text too.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 -- a bad format string still logs
            message = str(record.msg)
        record.msg = redact(message)
        record.args = None
        if record.exc_info and record.exc_info[0] and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
        if record.stack_info:
            record.stack_info = redact(record.stack_info)
        return True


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
