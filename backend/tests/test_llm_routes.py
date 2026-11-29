"""HTTP-surface tests for /api/llm/* (chat SSE relay, models, codex auth)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import routes_llm
from app.core.llm_proxy import codex_auth, codex_models


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEFYUI_USER_DATA_DIR", str(tmp_path))
    from app.config import settings
    from app.core.auth import TOKEN_HEADER, session_token
    from app.main import app
    with TestClient(app, base_url=f"http://127.0.0.1:{settings.PORT}") as c:
        c.headers[TOKEN_HEADER] = session_token()
        yield c


def mock_upstream(monkeypatch, handler):
    def factory():
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(routes_llm, "_client_factory", factory)


def chat_body(**overrides):
    base = {
        "provider": "openai",
        "model": "gpt-5.2",
        "messages": [{"role": "user", "content": "hi"}],
        "api_key": "sk-x",
    }
    base.update(overrides)
    return base


def sse_events_from(resp_text: str) -> list[dict]:
    return [json.loads(line[len("data: "):])
            for line in resp_text.splitlines() if line.startswith("data: ")]


def test_chat_streams_sse(client, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        body = (
            'data: {"choices": [{"delta": {"content": "yo"}, "finish_reason": "stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, content=body.encode(),
                              headers={"content-type": "text/event-stream"})
    mock_upstream(monkeypatch, handler)

    with client.stream("POST", "/api/llm/chat", json=chat_body()) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        events = sse_events_from(r.read().decode())
    assert events[0] == {"type": "text_delta", "text": "yo"}
    assert events[-1]["type"] == "done"


def test_chat_requires_key_for_key_providers(client):
    r = client.post("/api/llm/chat", json=chat_body(api_key=None))
    assert r.status_code == 400
    assert "api_key" in r.json()["detail"]


def test_chat_requires_base_url_for_custom(client):
    r = client.post("/api/llm/chat", json=chat_body(provider="custom", api_key=None))
    assert r.status_code == 400


def test_chat_codex_requires_login(client):
    r = client.post("/api/llm/chat", json=chat_body(provider="openai-codex", api_key=None))
    assert r.status_code == 400
    assert "sign" in r.json()["detail"].lower()


def test_chat_rejects_missing_session_token(client):
    from app.config import settings
    from app.main import app
    with TestClient(app, base_url=f"http://127.0.0.1:{settings.PORT}") as bare:
        r = bare.post("/api/llm/chat", json=chat_body())
    assert r.status_code in (401, 403)


def test_models_openai(client, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.openai.com/v1/models"
        assert request.headers["authorization"] == "Bearer sk-x"
        return httpx.Response(200, json={"data": [{"id": "gpt-5.2"}, {"id": "gpt-4.1"}]})
    mock_upstream(monkeypatch, handler)

    r = client.post("/api/llm/models", json={"provider": "openai", "api_key": "sk-x"})
    assert r.status_code == 200
    assert {"id": "gpt-4.1"} in r.json()["models"]
    assert r.json()["capabilities"] == {
        "reasoning_effort": True,
        "rich_model_catalog": False,
        "reasoning_stream": True,
    }


def test_models_codex_fallback_is_rich_and_backward_compatible(client):
    codex_models.clear_cache()
    r = client.post("/api/llm/models", json={"provider": "openai-codex"})
    assert r.status_code == 200
    body = r.json()
    assert any(model["id"] == "gpt-5.5" for model in body["models"])
    sol = next(model for model in body["models"] if model["id"] == "gpt-5.6-sol")
    assert sol["default_reasoning_effort"] == "low"
    assert {item["effort"] for item in sol["supported_reasoning_efforts"]} == {
        "low", "medium", "high", "xhigh", "max",
    }
    assert body["capabilities"] == {
        "reasoning_effort": True,
        "rich_model_catalog": True,
        "reasoning_stream": True,
    }


@pytest.mark.parametrize("provider", ["openrouter", "anthropic", "custom"])
def test_models_non_forwarding_provider_capabilities_are_false(
    client, monkeypatch, provider
):
    mock_upstream(
        monkeypatch,
        lambda request: httpx.Response(200, json={"data": [{"id": "model-1"}]}),
    )
    body = {"provider": provider, "api_key": "key"}
    if provider == "custom":
        body.update({"api_key": None, "base_url": "http://127.0.0.1:11434/v1"})
    r = client.post("/api/llm/models", json=body)
    assert r.status_code == 200
    assert r.json()["capabilities"] == {
        "reasoning_effort": False,
        "rich_model_catalog": False,
        "reasoning_stream": True,
    }


def test_chat_rejects_codex_ultra_even_when_logged_in(client, monkeypatch):
    monkeypatch.setattr(codex_auth, "status", lambda: {"status": "logged_in"})
    r = client.post(
        "/api/llm/chat",
        json=chat_body(
            provider="openai-codex",
            model="gpt-5.6-sol",
            api_key=None,
            reasoning_effort="ultra",
        ),
    )
    assert r.status_code == 400
    assert "multi-agent orchestration" in r.json()["detail"]


def test_models_upstream_error_becomes_502(client, monkeypatch):
    mock_upstream(monkeypatch, lambda request: httpx.Response(401, json={}))
    r = client.post("/api/llm/models", json={"provider": "openai", "api_key": "bad"})
    assert r.status_code == 502


def test_codex_status_and_logout(client):
    r = client.get("/api/llm/codex/status")
    assert r.json() == {"status": "logged_out"}
    r = client.post("/api/llm/codex/logout")
    assert r.json() == {"status": "logged_out"}


def test_chat_adapter_crash_becomes_terminal_error_event(client, monkeypatch):
    async def exploding_adapter(req, http_client):
        yield {"type": "text_delta", "text": "partial"}
        raise RuntimeError("adapter bug")

    monkeypatch.setitem(routes_llm._ADAPTERS, "openai", exploding_adapter)

    with client.stream("POST", "/api/llm/chat", json=chat_body()) as r:
        assert r.status_code == 200
        events = sse_events_from(r.read().decode())
    assert events[0] == {"type": "text_delta", "text": "partial"}
    assert events[-1]["type"] == "error"
    assert "proxy error" in events[-1]["message"]
    assert "adapter bug" in events[-1]["message"]


# -- r7 sec-net: an upstream's body is read up to a cap -----------------------

class _CountingBody(httpx.AsyncByteStream):
    """A body of *chunks* MiB that counts how much of it was pulled."""

    def __init__(self, chunks: int, head: bytes = b"") -> None:
        self.chunks, self.head, self.pulled = chunks, head, 0

    async def __aiter__(self):
        if self.head:
            yield self.head
        for _ in range(self.chunks):
            self.pulled += 1
            yield b"x" * (1024 * 1024)


def test_chat_error_body_is_not_read_whole(client, monkeypatch):
    """A (custom) endpoint answering 500 with an endless body used to be
    read whole into memory to show its first 500 characters."""
    body = _CountingBody(32)
    mock_upstream(monkeypatch, lambda request: httpx.Response(500, stream=body))
    resp = client.post("/api/llm/chat", json=chat_body(
        provider="custom", base_url="http://127.0.0.1:9/v1", api_key=None))
    assert resp.status_code == 200
    assert "upstream 500" in resp.text
    assert body.pulled <= 1


def test_models_listing_is_not_read_whole(client, monkeypatch):
    body = _CountingBody(32, head=b'{"data": [')
    mock_upstream(monkeypatch, lambda request: httpx.Response(200, stream=body))
    resp = client.post("/api/llm/models", json={
        "provider": "custom", "base_url": "http://127.0.0.1:9/v1"})
    assert resp.status_code == 502
    assert "too large" in resp.json()["detail"]
    assert body.pulled <= 9  # the 8 MiB cap, not the 32 MiB sent


def test_models_listing_does_not_follow_a_redirect(client, monkeypatch):
    """The key goes to the host it was sent for, never to a Location."""
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(302, headers={"location": "http://169.254.169.254/x"})
    mock_upstream(monkeypatch, handler)
    resp = client.post("/api/llm/models", json={
        "provider": "custom", "base_url": "http://127.0.0.1:9/v1", "api_key": "sk-x"})
    assert resp.status_code == 502
    assert seen == ["http://127.0.0.1:9/v1/models"]


# ── r7 xreview: bounded reads hold bounded memory and time ──────────────


class _Chunks(httpx.AsyncByteStream):
    """A streamed body, as the network delivers one (httpx reads a body
    given as bytes at once, before any cap could look at it)."""

    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


async def _stream_response(handler) -> tuple[httpx.AsyncClient, object]:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client, client.stream("GET", "http://upstream.test/x")


async def test_a_compressed_body_is_not_inflated_past_the_cap():
    """httpx inflates a whole network chunk before any cap looks at it:
    32 KB of gzip became 32 MB in memory to return 64 KB. The capped read
    inflates raw bytes with a bound instead."""
    import gzip
    import tracemalloc

    from app.core.llm_proxy._common import read_capped

    bomb = gzip.compress(b"\0" * (32 * 1024 * 1024), compresslevel=9)
    assert len(bomb) < 64 * 1024

    def handler(request):
        return httpx.Response(200, headers={"content-encoding": "gzip"},
                              stream=_Chunks([bomb]))

    client, ctx = await _stream_response(handler)
    tracemalloc.start()
    try:
        async with client, ctx as resp:
            raw, more = await read_capped(resp, 64 * 1024)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert raw == b"\0" * (64 * 1024) and more
    assert peak < 4 * 1024 * 1024, peak


async def test_a_small_compressed_body_round_trips():
    import gzip
    import zlib

    from app.core.llm_proxy._common import read_capped

    for encoding, packed in (("gzip", gzip.compress(b'{"data": []}')),
                             ("deflate", zlib.compress(b'{"data": []}')),
                             ("deflate", zlib.compress(b'{"data": []}')[2:-4])):
        def handler(request, packed=packed, encoding=encoding):
            return httpx.Response(200, headers={"content-encoding": encoding},
                                  stream=_Chunks([packed[:3], packed[3:]]))

        client, ctx = await _stream_response(handler)
        async with client, ctx as resp:
            assert await read_capped(resp, 1024) == (b'{"data": []}', False)


class _Trickle(httpx.AsyncByteStream):
    """*first*, then nothing until the test ends."""

    def __init__(self, first: bytes) -> None:
        self.first = first
        self.stop = asyncio.Event()

    async def __aiter__(self):
        yield self.first
        await self.stop.wait()
        yield b"never"


async def test_a_trickling_body_meets_an_overall_deadline():
    from app.core.llm_proxy._common import BodyDeadlineExceeded, read_capped

    stream = _Trickle(b"partial")
    client, ctx = await _stream_response(lambda r: httpx.Response(200, stream=stream))
    async with client, ctx as resp:
        with pytest.raises(BodyDeadlineExceeded) as caught:
            await read_capped(resp, 1024, deadline=0.2)
    stream.stop.set()
    assert caught.value.partial == b"partial"


async def test_the_error_body_stops_once_it_has_its_500_characters():
    """It used to wait for 64 KiB or the end of the stream to show 500
    characters; an upstream that sent 1000 and stalled held the request."""
    from app.core.llm_proxy._common import error_body

    stream = _Trickle(b"e" * 1000)
    client, ctx = await _stream_response(lambda r: httpx.Response(500, stream=stream))
    async with client, ctx as resp:
        text = await error_body(resp)  # would wait ERROR_BODY_DEADLINE_S
    stream.stop.set()
    assert text == "e" * 500


def test_models_listing_keeps_only_string_ids(client, monkeypatch):
    data = [{"id": []}, {"id": {}}, {"id": None}, {"id": 5}, {"id": ""},
            {"id": "b"}, {"id": "a"}, "not-a-dict"]
    mock_upstream(monkeypatch, lambda request: httpx.Response(200, json={"data": data}))
    resp = client.post("/api/llm/models", json={
        "provider": "custom", "base_url": "http://127.0.0.1:9/v1"})
    assert resp.status_code == 200
    assert resp.json()["models"] == [{"id": "a"}, {"id": "b"}]
