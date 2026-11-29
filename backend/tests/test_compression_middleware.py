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


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "127.0.0.2", "::ffff:127.0.0.2",
                                  "0:0:0:0:0:0:0:1", "localhost"])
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
    """Each streamed chunk reaches the client before the next is made.

    The generator looks, before it makes chunk ``i + 1``, whether the client
    already holds chunk ``i``: a middleware that held the stream back and
    sent it all at the end would leave every look False (the earlier test
    only read the first body after the whole response was done).
    """
    seen: list[int] = []
    looks: list[bool] = []

    async def ndjson(request):
        async def gen():
            for i in range(3):
                if i:
                    looks.append(len(seen) >= i)
                yield (json.dumps({"i": i, "pad": "y" * 2000}) + "\n").encode()
        return StreamingResponse(gen(), media_type="application/x-ndjson")

    app = JsonGZipMiddleware(Starlette(routes=[Route("/ndjson", ndjson)]))

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            seen.append(len(seen))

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
    assert looks == [True, True]
    assert len(seen) == 3


@pytest.mark.parametrize("accept,compressed", [
    ("gzip", True),
    ("gzip;q=0.5", True),
    ("*", True),
    ("br, *;q=0.1", True),
    ("br, gzip;q=0", False),
    ("gzip;q=0, *", False),
    ("*;q=0", False),
    ("xgzip", False),
    ("identity", False),
    ("gzip;q=bogus", False),
])
async def test_accept_encoding_is_negotiated_with_q_values(accept, compressed):
    async with _client(_app()) as c:
        resp, raw = await _raw(c, "/big", accept=accept)
    assert (resp.headers.get("content-encoding") == "gzip") is compressed
    # Either way the representation depends on Accept-Encoding.
    assert "accept-encoding" in resp.headers.get("vary", "").lower()
    assert json.loads(gzip.decompress(raw) if compressed else raw) == BIG


async def test_an_ineligible_response_does_not_claim_to_vary():
    async with _client(_app()) as c:
        resp, _ = await _raw(c, "/small")
    assert "accept-encoding" not in resp.headers.get("vary", "").lower()


async def test_json_seq_and_parameters_are_matched_by_exact_type():
    async def seq(request):
        return Response(b"x" * 4000, media_type="application/json-seq")

    async def with_charset(request):
        return Response(b"y" * 4000, headers={"Content-Type": "Text/Plain; charset=utf-8"})

    app = JsonGZipMiddleware(Starlette(routes=[Route("/seq", seq),
                                               Route("/txt", with_charset)]))
    async with _client(app) as c:
        resp, _ = await _raw(c, "/seq")
        assert "content-encoding" not in resp.headers
        resp, raw = await _raw(c, "/txt")
    assert resp.headers["content-encoding"] == "gzip"
    assert gzip.decompress(raw) == b"y" * 4000


async def test_no_transform_is_respected():
    async def nt(request):
        return JSONResponse(BIG, headers={"Cache-Control": "no-transform"})

    async with _client(JsonGZipMiddleware(Starlette(routes=[Route("/nt", nt)]))) as c:
        resp, raw = await _raw(c, "/nt")
    assert "content-encoding" not in resp.headers
    assert json.loads(raw) == BIG


async def test_more_bytes_than_declared_are_not_all_held():
    """A body that outgrows its declared length is sent uncompressed as it
    arrives: the cap bounds the bytes held, not only the declared number."""
    forwarded_before_end: list[int] = []
    sent: list[dict] = []

    async def lying(scope, receive, send):
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", b"2000")]})
        for i in range(4):
            await send({"type": "http.response.body", "body": b"a" * 1500,
                        "more_body": i < 3})
            forwarded_before_end.append(len(sent))

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "GET", "path": "/", "raw_path": b"/",
             "query_string": b"", "headers": [(b"accept-encoding", b"gzip")],
             "client": ("10.1.2.3", 1), "server": ("test", 80), "scheme": "http",
             "root_path": "", "http_version": "1.1"}
    await JsonGZipMiddleware(lying)(scope, None, send)
    start = sent[0]
    assert b"content-encoding" not in dict(start["headers"])
    assert b"".join(m.get("body", b"") for m in sent[1:]) == b"a" * 6000
    # The second chunk passed the declared 2000: from there nothing waits.
    assert forwarded_before_end[1] >= 2


def _static_app(tmp_path):
    """A static folder behind a BaseHTTPMiddleware (as the guards wrap the
    real app), gzip outside: the SPA's bundles reach a remote client so."""
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.routing import Mount
    from starlette.staticfiles import StaticFiles

    assets = tmp_path / "assets"
    assets.mkdir()
    js = assets / "index.js"
    js.write_bytes(b"export const answer = 42;\n" * 2000)
    (assets / "model.pt").write_bytes(b"\x80\x02" + b"w" * 50_000)
    (assets / "image.png").write_bytes(b"\x89PNG" + b"p" * 50_000)

    async def passthrough(request, call_next):
        return await call_next(request)

    async def download(request):
        # As routes_models / routes_images hand out a file: octet-stream
        # (``mimetypes`` alone calls a ``.pt`` text/plain).
        from starlette.responses import FileResponse

        name = request.path_params["name"]
        return FileResponse(assets / name, filename=name,
                            media_type="application/octet-stream")

    inner = Starlette(routes=[Mount("/assets", app=StaticFiles(directory=assets)),
                              Route("/download/{name}", download)])
    inner.add_middleware(BaseHTTPMiddleware, dispatch=passthrough)
    return JsonGZipMiddleware(inner), js


async def test_a_static_bundle_is_gzipped_for_a_remote_client(tmp_path):
    app, js = _static_app(tmp_path)
    async with _client(app) as c:
        resp, raw = await _raw(c, "/assets/index.js")
    assert resp.status_code == 200
    assert resp.headers["content-encoding"] == "gzip"
    assert gzip.decompress(raw) == js.read_bytes()
    assert int(resp.headers["content-length"]) == len(raw) < js.stat().st_size
    assert "accept-ranges" not in resp.headers
    assert resp.headers["etag"].startswith("W/")
    assert "accept-encoding" in resp.headers["vary"].lower()


async def test_a_ranged_request_for_a_bundle_is_a_plain_206(tmp_path):
    app, js = _static_app(tmp_path)
    async with _client(app) as c:
        async with c.stream("GET", "/assets/index.js", headers={
                "Accept-Encoding": "gzip", "Range": "bytes=0-99"}) as resp:
            raw = b"".join([chunk async for chunk in resp.aiter_raw()])
        # If-Range alone (a full 200 when it does not match) is not
        # compressed either: the client may be resuming identity bytes.
        if_range = await c.get("/assets/index.js", headers={
            "Accept-Encoding": "gzip", "If-Range": '"nope"'})
    assert resp.status_code == 206
    assert "content-encoding" not in resp.headers
    assert resp.headers["accept-ranges"] == "bytes"
    assert raw == js.read_bytes()[:100]
    assert "content-encoding" not in if_range.headers


async def test_a_range_request_answered_200_is_not_compressed():
    """A server may ignore Range and answer 200 with the whole file; the
    client asked for identity bytes by offset, so it gets identity."""
    sent: list[dict] = []

    async def whole_file(scope, receive, send):
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"text/javascript"),
                                (b"accept-ranges", b"bytes"),
                                (b"content-length", b"4000")]})
        await send({"type": "http.response.body", "body": b"j" * 4000})

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "GET", "path": "/", "raw_path": b"/",
             "query_string": b"", "headers": [(b"accept-encoding", b"gzip"),
                                              (b"range", b"bytes=10-")],
             "client": ("10.1.2.3", 1), "server": ("test", 80), "scheme": "http",
             "root_path": "", "http_version": "1.1"}
    await JsonGZipMiddleware(whole_file)(scope, None, send)
    assert b"content-encoding" not in dict(sent[0]["headers"])
    assert sent[1]["body"] == b"j" * 4000


async def test_head_and_get_of_a_bundle_do_not_contradict(tmp_path):
    """HEAD says what GET sends: gzip, no Accept-Ranges, the same weak ETag;
    it omits Content-Length (RFC 9110 8.6) rather than claim the
    uncompressed length the GET will not send."""
    app, _ = _static_app(tmp_path)
    async with _client(app) as c:
        get = await c.get("/assets/index.js", headers={"Accept-Encoding": "gzip"})
        head = await c.head("/assets/index.js", headers={"Accept-Encoding": "gzip"})
        plain = await c.head("/assets/index.js", headers={"Accept-Encoding": "identity"})
    assert head.status_code == 200 and head.content == b""
    for name in ("content-encoding", "etag", "content-type", "vary"):
        assert head.headers.get(name) == get.headers.get(name), name
    assert "accept-ranges" not in head.headers
    assert "content-length" not in head.headers
    # Without gzip, HEAD describes the identity file exactly, and varies.
    assert "content-encoding" not in plain.headers
    assert plain.headers["accept-ranges"] == "bytes"
    assert "accept-encoding" in plain.headers["vary"].lower()


@pytest.mark.parametrize("url,name", [("/download/model.pt", "model.pt"),
                                      ("/download/image.png", "image.png"),
                                      ("/assets/image.png", "image.png")])
async def test_downloads_off_the_allow_list_are_never_compressed(tmp_path, url, name):
    app, _ = _static_app(tmp_path)
    async with _client(app) as c:
        resp, raw = await _raw(c, url)
    assert resp.status_code == 200
    assert "content-encoding" not in resp.headers
    assert raw == (tmp_path / "assets" / name).read_bytes()


async def test_a_conditional_get_of_a_bundle_still_gets_its_304(tmp_path):
    app, _ = _static_app(tmp_path)
    async with _client(app) as c:
        first = await c.get("/assets/index.js", headers={"Accept-Encoding": "gzip"})
        again = await c.get("/assets/index.js", headers={
            "Accept-Encoding": "gzip", "If-None-Match": first.headers["etag"]})
        identity = await c.get("/assets/index.js", headers={"Accept-Encoding": "identity"})
        again_identity = await c.get("/assets/index.js", headers={
            "Accept-Encoding": "identity", "If-None-Match": identity.headers["etag"]})
    assert again.status_code == 304 and again.content == b""
    assert again_identity.status_code == 304


async def test_a_pathsend_server_gets_files_as_they_are(tmp_path):
    """With the pathsend extension a FileResponse may send no body bytes at
    all, so nothing could be compressed: a file is left alone (HEAD too)."""
    app, js = _static_app(tmp_path)
    sent: list[dict] = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    for method in ("GET", "HEAD"):
        sent.clear()
        scope = {"type": "http", "method": method, "path": "/assets/index.js",
                 "raw_path": b"/assets/index.js", "query_string": b"",
                 "headers": [(b"accept-encoding", b"gzip")],
                 "client": ("10.1.2.3", 1), "server": ("test", 80),
                 "scheme": "http", "root_path": "", "http_version": "1.1",
                 "extensions": {"http.response.pathsend": {}}}
        await app(scope, receive, send)
        headers = dict(sent[0]["headers"])
        assert b"content-encoding" not in headers, method
        assert headers[b"accept-ranges"] == b"bytes", method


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
