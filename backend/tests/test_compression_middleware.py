"""JsonGZipMiddleware: whole JSON/text bodies to remote clients only.

What must stay untouched matters as much as what is compressed: streamed
bodies (NDJSON, the LLM proxy, Server-Sent Events), binary downloads, small
bodies, clients that did not offer gzip, and loopback clients.
"""

from __future__ import annotations

import asyncio
import gzip
import json

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from app.config import settings
from app.core.auth import TOKEN_HEADER, session_token
from app.core.compression import JsonGZipMiddleware
from app.main import app as real_app

BIG = {"items": [{"name": f"node-{i}", "description": "x" * 40} for i in range(400)]}


async def _big(request):
    return JSONResponse(BIG)


async def _small(request):
    return JSONResponse({"ok": True})


async def _ndjson(request):
    async def gen():
        for i in range(3):
            yield (json.dumps({"i": i, "pad": "y" * 2000}) + "\n").encode()
    return StreamingResponse(gen(), media_type="application/x-ndjson")


async def _sse(request):
    async def gen():
        yield b"data: " + b"z" * 4000 + b"\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")


async def _binary(request):
    return Response(b"\0" * 8000, media_type="application/octet-stream")


async def _encoded(request):
    return Response(gzip.compress(b"a" * 5000), media_type="application/json",
                    headers={"Content-Encoding": "gzip"})


def _app():
    inner = Starlette(routes=[
        Route("/big", _big), Route("/small", _small), Route("/ndjson", _ndjson),
        Route("/sse", _sse), Route("/bin", _binary), Route("/enc", _encoded),
    ])
    return JsonGZipMiddleware(inner)


def _client(app, host="10.1.2.3"):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(host, 5555)),
        base_url="http://test")


async def _raw(client, path, accept="gzip"):
    """(headers, raw bytes) without httpx decoding the body."""
    headers = {"Accept-Encoding": accept} if accept else {"Accept-Encoding": "identity"}
    async with client.stream("GET", path, headers=headers) as resp:
        raw = b"".join([chunk async for chunk in resp.aiter_raw()])
        return resp, raw


async def test_remote_json_is_gzipped_and_round_trips():
    async with _client(_app()) as c:
        resp, raw = await _raw(c, "/big")
    assert resp.headers["content-encoding"] == "gzip"
    assert "accept-encoding" in resp.headers["vary"].lower()
    assert int(resp.headers["content-length"]) == len(raw)
    assert json.loads(gzip.decompress(raw)) == BIG
    assert len(raw) < len(json.dumps(BIG)) / 4


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "127.0.0.2"])
async def test_loopback_is_not_compressed(host):
    async with _client(_app(), host=host) as c:
        resp, raw = await _raw(c, "/big")
    assert "content-encoding" not in resp.headers
    assert json.loads(raw) == BIG


@pytest.mark.parametrize("path", ["/ndjson", "/sse", "/bin", "/small"])
async def test_streams_binaries_and_small_bodies_pass_through(path):
    async with _client(_app()) as c:
        resp, raw = await _raw(c, path)
        expected = (await _raw(_client(_app(), host="127.0.0.1"), path))[1]
    assert "content-encoding" not in resp.headers
    assert raw == expected


async def test_ndjson_chunks_are_not_held_back():
    """Every streamed chunk reaches the client as sent, none buffered."""
    sent: list[dict] = []
    app = _app()

    async def send(message):
        sent.append(message)

    calls = 0
    never = asyncio.Event()

    async def receive():
        # The request once, then nothing until the stream is done (a
        # receive that always returns at once would spin Starlette's
        # disconnect listener without ever yielding).
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"type": "http.request", "body": b"", "more_body": False}
        await never.wait()

    scope = {"type": "http", "method": "GET", "path": "/ndjson", "raw_path": b"/ndjson",
             "query_string": b"", "headers": [(b"accept-encoding", b"gzip")],
             "client": ("10.1.2.3", 1), "server": ("test", 80), "scheme": "http",
             "root_path": "", "http_version": "1.1"}
    await app(scope, receive, send)
    bodies = [m.get("body", b"") for m in sent if m["type"] == "http.response.body"]
    assert [b for b in bodies if b][0].startswith(b'{"i": 0')


async def test_already_encoded_and_no_accept_pass_through():
    async with _client(_app()) as c:
        resp, raw = await _raw(c, "/enc")
        assert resp.headers["content-encoding"] == "gzip"
        assert gzip.decompress(raw) == b"a" * 5000
        resp2, raw2 = await _raw(c, "/big", accept=None)
    assert "content-encoding" not in resp2.headers
    assert json.loads(raw2) == BIG


async def test_real_app_node_list_is_identical_compressed_or_not():
    headers = {TOKEN_HEADER: session_token()}
    base = f"http://127.0.0.1:{settings.PORT}"
    remote = httpx.AsyncClient(transport=httpx.ASGITransport(app=real_app, client=("10.1.2.3", 1)),
                               base_url=base, headers=headers)
    local = httpx.AsyncClient(transport=httpx.ASGITransport(app=real_app),
                              base_url=base, headers=headers)
    async with remote, local:
        r = await remote.get("/api/nodes", headers={"Accept-Encoding": "gzip"})
        lo = await local.get("/api/nodes", headers={"Accept-Encoding": "gzip"})
    assert r.status_code == lo.status_code == 200
    assert r.headers.get("content-encoding") == "gzip"
    assert "content-encoding" not in lo.headers
    assert r.json() == lo.json()


async def _partial(request):
    return Response(json.dumps(BIG).encode(), status_code=206, media_type="application/json")


async def test_partial_and_oversized_bodies_pass_through():
    inner = Starlette(routes=[Route("/partial", _partial), Route("/big", _big)])
    async with _client(JsonGZipMiddleware(inner)) as c:
        resp, _ = await _raw(c, "/partial")
        assert resp.status_code == 206 and "content-encoding" not in resp.headers
    async with _client(JsonGZipMiddleware(inner, maximum_size=1000)) as c:
        resp, raw = await _raw(c, "/big")
    assert "content-encoding" not in resp.headers
    assert json.loads(raw) == BIG
