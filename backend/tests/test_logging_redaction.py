"""r7 sec-net: one redaction filter on every handler ``setup_logging`` adds.

Before it, httpx's own INFO line (``HTTP Request: POST <url> ...``) wrote a
custom LLM endpoint's full URL -- userinfo and query string included -- to
stderr and ``codefyui.log`` at the default ``LOG_LEVEL=INFO``. A key in a
URL (``?key=...``, ``https://user:token@proxy/v1``) went to the log file.
"""

from __future__ import annotations

import logging

import httpx
import pytest

from app.core.logging_config import RedactingFilter, redact, setup_logging

SECRET = "sk-live-0123456789abcdefSECRET"


@pytest.fixture
def restore_root():
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    httpx_level = logging.getLogger("httpx").level
    yield
    for handler in root.handlers:
        if handler not in handlers:
            handler.close()
    root.handlers[:] = handlers
    root.setLevel(level)
    logging.getLogger("httpx").setLevel(httpx_level)


def _log_text(tmp_path) -> str:
    for handler in logging.getLogger().handlers:
        handler.flush()
    return (tmp_path / "codefyui.log").read_text(encoding="utf-8")


def test_httpx_request_line_does_not_write_a_key_in_the_url(tmp_path, restore_root):
    setup_logging(level="INFO", log_dir=tmp_path)
    # httpx logs at INFO; a lower threshold must not bring the key back.
    logging.getLogger("httpx").setLevel(logging.INFO)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": []})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        client.get(f"https://proxyuser:{SECRET}@llm.example/v1/models")
        client.get(f"https://llm.example/v1/models?key={SECRET}&x=1")

    text = _log_text(tmp_path)
    assert "HTTP Request" in text  # the line is still there, minus the key
    assert SECRET not in text
    assert "llm.example" in text


@pytest.mark.parametrize("message", [
    f"Authorization: Bearer {SECRET}",
    f"authorization=bearer {SECRET}",
    f"x-api-key: {SECRET}",
    f"{{'x-api-key': '{SECRET}'}}",
    f"key is {SECRET}",
    f"GET /v1?api_key={SECRET}",
    f"GET /v1?access_token={SECRET}&page=2",
    f"wss://worker:{SECRET}@cp.example/ws",
    "sk-ant-api03-" + "A" * 40,
])
def test_redact_covers_the_usual_secret_shapes(message):
    out = redact(message)
    assert SECRET not in out
    assert "A" * 40 not in out


def test_redact_leaves_ordinary_text_alone():
    text = "run 1f2e3d finished in 12.5 s; GET /api/runs?page=2 key-value pairs"
    assert redact(text) == text


def test_filter_redacts_args_and_exception_text(tmp_path, restore_root):
    setup_logging(level="INFO", log_dir=tmp_path)
    log = logging.getLogger("app.test_redaction")
    log.warning("upstream said %s", f"bad key {SECRET}")
    try:
        raise RuntimeError(f"Authorization: Bearer {SECRET}")
    except RuntimeError:
        log.exception("crashed")
    text = _log_text(tmp_path)
    assert SECRET not in text
    assert "crashed" in text and "RuntimeError" in text


def test_every_handler_carries_the_filter(tmp_path, restore_root):
    setup_logging(level="INFO", log_dir=tmp_path, json_format=True)
    handlers = logging.getLogger().handlers
    assert len(handlers) == 2
    for handler in handlers:
        assert any(isinstance(f, RedactingFilter) for f in handler.filters)
