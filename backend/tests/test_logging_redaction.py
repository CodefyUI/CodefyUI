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
#: The session token's shape (``secrets.token_urlsafe``): no prefix to match.
SESSION_TOKEN = "q3Jx_8vVbT0kLm2NnPzR5sWy7Ua9Cd1EfGh4Ij6Kl"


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


#: Opaque secrets, one per rule, with no provider prefix: only the rule a
#: case names can catch it (r7 xreview: every case used one ``sk-`` key,
#: which the provider-key rule alone caught, so the other rules went
#: untested).
OPAQUE = "q8ZvN3opaqueVALUE7tRw"
OPAQUE2 = "m2KdX9secondPART4yLs"

#: (rule name, input, secrets that must not survive).
RULE_CASES = [
    ("header", f"Authorization: Bearer {OPAQUE}", [OPAQUE]),
    ("header", f"authorization=bearer {OPAQUE}", [OPAQUE]),
    ("header", f"Cookie: session={OPAQUE}; refresh={OPAQUE2}", [OPAQUE, OPAQUE2]),
    ("header", f"Set-Cookie: a={OPAQUE}; Secure, b={OPAQUE2}", [OPAQUE, OPAQUE2]),
    ("header", f'Authorization: Digest username="alice", response="{OPAQUE}"',
     [OPAQUE]),
    ("quoted header", f"{{'x-api-key': '{OPAQUE}'}}", [OPAQUE]),
    ("quoted header", f"{{'cookie': 'a={OPAQUE}; b={OPAQUE2}'}}", [OPAQUE, OPAQUE2]),
    ("quoted header", f'{{"authorization": "Digest response=\\"{OPAQUE}\\""}}',
     [OPAQUE]),
    ("token header", f"x-api-key: {OPAQUE}", [OPAQUE]),
    ("query", f"GET /v1?api_key={OPAQUE}", [OPAQUE]),
    ("query", f"GET /v1?access_token={OPAQUE}&page=2", [OPAQUE]),
    ("query", f"GET /?access%5Ftoken={OPAQUE}", [OPAQUE]),
    ("query", f"GET /?%6bey={OPAQUE}", [OPAQUE]),
    ("userinfo", f"wss://worker:{OPAQUE}@cp.example/ws", [OPAQUE]),
    ("userinfo", f"see ...https://alice:{OPAQUE}@example.com/v1", [OPAQUE]),
    ("field", f'{{"access_token": "{OPAQUE}", "client_secret": "{OPAQUE2}"}}',
     [OPAQUE, OPAQUE2]),
    ("field", f"{{'refresh_token': '{OPAQUE}'}}", [OPAQUE]),
    ("provider key", f"key is {SECRET}", [SECRET]),
    ("provider key", "sk-ant-api03-" + "A" * 40, ["A" * 40]),
]


@pytest.mark.parametrize("rule,message,secrets", RULE_CASES)
def test_redact_covers_the_usual_secret_shapes(rule, message, secrets):
    out = redact(message)
    for secret in secrets:
        assert secret not in out, (rule, out)


@pytest.mark.parametrize("rule,message,secrets", RULE_CASES)
def test_redaction_is_idempotent(rule, message, secrets):
    """The filter runs once per handler on a record they share, so a second
    pass must not change the first one's output (it used to append a ``]``
    to every ``Bearer [REDACTED]``)."""
    once = redact(message)
    assert redact(once) == once


@pytest.mark.parametrize("rule", sorted({case[0] for case in RULE_CASES}))
def test_each_rule_is_the_one_that_catches_its_cases(rule, monkeypatch):
    """Without the rule, at least one of its cases leaks: the cases test the
    rule, not some other rule that happens to match the same secret."""
    from app.core import logging_config

    names = [entry[0] for entry in logging_config._REDACTIONS]
    assert rule in names
    monkeypatch.setattr(logging_config, "_REDACTIONS", tuple(
        entry for entry in logging_config._REDACTIONS if entry[0] != rule))
    leaked = [message for name, message, secrets in RULE_CASES if name == rule
              and any(s in logging_config.redact(message) for s in secrets)]
    assert leaked


def test_an_at_sign_in_a_query_is_not_userinfo():
    text = "GET http://example.com/a?x=foo@bar"
    assert redact(text) == text


def test_uvicorn_access_line_keeps_its_arguments(tmp_path, restore_root):
    """uvicorn's ``AccessFormatter`` unpacks five ``args``; the filter used
    to set them to None, so every access line raised inside logging once
    access logging was on. Through the real formatter, with a token in the
    query."""
    import io

    from uvicorn.logging import AccessFormatter

    setup_logging(level="INFO")
    sink = io.StringIO()
    handler = logging.StreamHandler(sink)
    handler.setFormatter(AccessFormatter(
        '%(client_addr)s - "%(request_line)s" %(status_code)s', use_colors=False))
    handler.addFilter(RedactingFilter())
    handler.handleError = lambda record: (_ for _ in ()).throw(  # type: ignore
        AssertionError("the access line failed to format"))
    log = logging.getLogger("uvicorn.access.test_redaction")
    log.propagate = False
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        log.info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:5555", "GET",
                 f"/ws/execution?token={SESSION_TOKEN}", "1.1", 200)
        # Twice through the filter: a second handler on the same record.
        log.info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:5555", "GET",
                 "/api/nodes", "1.1", 200)
    finally:
        log.removeHandler(handler)
    text = sink.getvalue()
    assert SESSION_TOKEN not in text
    assert '"GET /ws/execution?token=[REDACTED] HTTP/1.1" 200' in text
    assert '"GET /api/nodes HTTP/1.1" 200' in text


def test_a_secret_split_across_template_and_argument_is_still_redacted(
        tmp_path, restore_root):
    setup_logging(level="INFO", log_dir=tmp_path)
    logging.getLogger("app.test_redaction").warning(
        "Authorization: %s", f"Bearer {OPAQUE}")
    text = _log_text(tmp_path)
    assert OPAQUE not in text and "Authorization: Bearer [REDACTED]" in text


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


def test_uvicorn_websocket_accept_line_does_not_write_the_session_token(
        tmp_path, restore_root):
    """The editor opens its WebSockets with ``?token=<session token>``
    (browsers cannot set headers there), and uvicorn logs every accepted
    WebSocket at INFO on ``uvicorn.error`` -- its own handler, which does
    not propagate -- with the path and query: the session token went to
    the server's stderr on each connect."""
    import io
    import logging.config

    from uvicorn.config import LOGGING_CONFIG

    saved = {name: (list(logging.getLogger(name).handlers),
                    logging.getLogger(name).propagate,
                    logging.getLogger(name).level)
             for name in ("uvicorn", "uvicorn.error", "uvicorn.access")}
    try:
        logging.config.dictConfig(LOGGING_CONFIG)  # what uvicorn.Config does
        setup_logging(level="INFO")  # what the app's lifespan does after
        sink = io.StringIO()
        for handler in logging.getLogger("uvicorn").handlers:
            handler.setStream(sink)
        logging.getLogger("uvicorn.error").info(
            '%s - "WebSocket %s" [accepted]', "127.0.0.1:50000",
            f"/ws/execution?token={SESSION_TOKEN}")
        text = sink.getvalue()
    finally:
        for name, (handlers, propagate, level) in saved.items():
            log = logging.getLogger(name)
            log.handlers[:] = handlers
            log.propagate = propagate
            log.setLevel(level)
    assert "WebSocket /ws/execution?token=" in text
    assert SESSION_TOKEN not in text


def test_redaction_scans_a_long_blob_once():
    """A long run of scheme characters is not rescanned from every offset.

    The userinfo rule is anchored on the literal ``://``, so a blob with no
    ``://`` in it yields no candidate at all, whatever comes before the
    scheme (the earlier lookbehind made ``...https://user:pw@`` slip past).
    Each blob below took minutes when rescanned per offset.
    """
    from app.core import logging_config

    userinfo = dict((name, pattern) for name, pattern, _ in
                    logging_config._REDACTIONS)["userinfo"]
    assert userinfo.pattern.startswith("(://)")
    for blob in ("ab12" * 50_000, "a." * 100_000, "a-" * 100_000,
                 "?a" * 100_000, "Cookie" * 30_000):
        assert logging_config.redact(blob) == blob
    blob = "ab12" * 50_000
    line = f"{blob} https://user:hunter2@example.com/v1"
    assert "hunter2" not in logging_config.redact(line)
    assert "x-https://user:hunter2@" not in logging_config.redact(
        "x-https://user:hunter2@example.com")
