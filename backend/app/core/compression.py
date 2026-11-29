"""Gzip for whole JSON and text responses sent to a non-loopback client.

Starlette's ``GZipMiddleware`` compresses every response type except
``text/event-stream``, streamed bodies included, and buffers a streamed
chunk inside zlib until enough bytes arrive. That would hold back the
NDJSON and proxy streams this server sends, recompress model and image
downloads, and break ``Content-Length`` on ranged file responses. This one
is deliberately narrower:

- only a ``200`` that declares its ``Content-Length`` (between
  ``minimum_size`` and ``maximum_size``) is considered. A stream declares
  none, so NDJSON, Server-Sent Events and the LLM proxy pass through chunk
  by chunk. The body is collected first because ``BaseHTTPMiddleware`` (the
  auth and Host guards) re-sends every response in chunks, so a response
  that declares a length is held until its last chunk: no route here
  streams with a declared length. If the bytes that arrive outgrow the
  declared length or ``maximum_size``, what was held goes out uncompressed
  and the rest follows as it comes;
- only an allow-listed media type, matched exactly (JSON, HTML, CSS,
  JavaScript, SVG, plain text; ``application/json-seq`` is not JSON);
- a file (a response that advertises ``Accept-Ranges``: every
  ``FileResponse``, the SPA's JavaScript and CSS bundles included) only
  for a plain ``GET``: no ``Range``, no ``If-Range``, and a server without
  the ``pathsend`` extension (a pathsend body cannot be compressed, so the
  file would be sent as it is). A compressed file always goes out gzip
  (even in the rare case gzip does not shrink it, so ``HEAD`` can say so
  in advance), loses ``Accept-Ranges`` (the gzip bytes are not
  range-addressable here) and gets a weak ``ETag``, so a cache never
  mixes the two representations. A ranged request, a ``206`` and a
  ``304`` pass untouched;
- ``HEAD`` of such a file gets the headers the ``GET`` would get, except
  ``Content-Length``, which it omits: RFC 9110 section 8.6 lets a server
  omit ``Content-Length`` on ``HEAD`` and forbids one other than the
  length the ``GET`` would send, which is not known without compressing;
- never when the response already carries ``Content-Encoding`` or
  ``Cache-Control: no-transform``;
- only when the request accepts ``gzip`` (``Accept-Encoding`` parsed with
  its ``q`` values: ``gzip;q=0`` refuses it, ``*`` accepts it). An eligible
  response says ``Vary: Accept-Encoding`` whether or not it was compressed
  this time;
- never for a loopback client (by address: ``127.0.0.0/8``, ``::1`` and
  their IPv4-mapped forms). On ``127.0.0.1`` the bytes cost nothing to move
  and compressing ``GET /api/nodes`` (about 300 KB) costs several
  milliseconds, so compression only pays when the editor is reached over a
  network (a non-loopback bind).

Level 1: on the node list it gets a quarter of the size for a fraction of
the CPU of level 6 or 9 (measured in the round-7 performance report).
"""

from __future__ import annotations

import gzip
import ipaddress

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

COMPRESSIBLE_TYPES = frozenset((
    "application/json",
    "application/javascript",
    "text/javascript",
    "text/html",
    "text/css",
    "text/plain",
    "image/svg+xml",
))

#: Largest body held in memory to compress (8 MiB), declared or received.
MAXIMUM_SIZE = 8 * 1024 * 1024


def _is_loopback(scope: Scope) -> bool:
    client = scope.get("client")
    if not client:
        # No peer recorded (in-process test transports): treat as local.
        return True
    host = str(client[0])
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return False
    mapped = getattr(address, "ipv4_mapped", None)
    return (mapped or address).is_loopback


def accepts_gzip(header: str) -> bool:
    """Whether an ``Accept-Encoding`` value accepts gzip: a ``gzip`` (or
    ``x-gzip``) entry with ``q`` above zero, else a ``*`` entry with one."""
    gzip_q: float | None = None
    star_q: float | None = None
    for item in header.split(","):
        name, _, params = item.partition(";")
        name = name.strip().lower()
        q = 1.0
        for param in params.split(";"):
            key, _, value = param.partition("=")
            if key.strip().lower() == "q":
                try:
                    q = float(value.strip())
                except ValueError:
                    q = 0.0
        if name in ("gzip", "x-gzip"):
            gzip_q = q if gzip_q is None else max(gzip_q, q)
        elif name == "*":
            star_q = q
    if gzip_q is not None:
        return gzip_q > 0
    return star_q is not None and star_q > 0


def _as_gzip(headers: MutableHeaders) -> None:
    """Headers of the gzip representation of an identity response."""
    headers["Content-Encoding"] = "gzip"
    if "accept-ranges" in headers:
        # The compressed bytes are not range-addressable here.
        del headers["accept-ranges"]
    if "etag" in headers and not headers["etag"].startswith("W/"):
        # The bytes differ from the identity representation.
        headers["ETag"] = "W/" + headers["etag"]


class JsonGZipMiddleware:
    def __init__(self, app: ASGIApp, minimum_size: int = 1024,
                 compresslevel: int = 1, skip_loopback: bool = True,
                 maximum_size: int = MAXIMUM_SIZE) -> None:
        self.app = app
        self.minimum_size = minimum_size
        self.maximum_size = maximum_size
        self.compresslevel = compresslevel
        self.skip_loopback = skip_loopback

    def _eligible(self, message: Message, file_ok: bool) -> int | None:
        """The declared length of a response this may compress, else None.
        A file (``Accept-Ranges``) only when *file_ok*: a plain GET or
        HEAD, nothing ranged."""
        if message.get("status", 200) != 200:
            return None
        headers = Headers(raw=message.get("headers", []))
        if "content-encoding" in headers:
            return None
        if "accept-ranges" in headers and not file_ok:
            return None
        if "no-transform" in headers.get("cache-control", "").lower():
            return None
        media_type = headers.get("content-type", "").split(";", 1)[0]
        if media_type.strip().lower() not in COMPRESSIBLE_TYPES:
            return None
        try:
            length = int(headers.get("content-length", ""))
        except ValueError:
            # No declared length: a stream. Never buffered.
            return None
        if self.minimum_size <= length <= self.maximum_size:
            return length
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or (self.skip_loopback and _is_loopback(scope)):
            await self.app(scope, receive, send)
            return
        request = Headers(scope=scope)
        gzip_ok = accepts_gzip(request.get("accept-encoding", ""))
        method = scope.get("method", "GET").upper()
        file_ok = (method in ("GET", "HEAD") and "range" not in request
                   and "if-range" not in request
                   and "http.response.pathsend" not in scope.get("extensions", {}))
        is_file = False

        start: Message | None = None
        declared = 0
        chunks: list[bytes] = []
        held = 0
        passthrough = False

        async def flush_uncompressed() -> None:
            nonlocal start, passthrough
            first, start = start, None
            passthrough = True
            await send(first)
            if chunks:
                await send({"type": "http.response.body",
                            "body": b"".join(chunks), "more_body": True})
                chunks.clear()

        async def wrapped(message: Message) -> None:
            nonlocal start, declared, held, passthrough, is_file
            kind = message["type"]
            if kind == "http.response.start":
                length = self._eligible(message, file_ok)
                if length is None:
                    passthrough = True
                    await send(message)
                    return
                # The representation depends on Accept-Encoding from here
                # on, whether or not this request gets gzip.
                headers = MutableHeaders(raw=list(message.get("headers", [])))
                headers.add_vary_header("Accept-Encoding")
                message = {**message, "headers": headers.raw}
                if not gzip_ok:
                    passthrough = True
                    await send(message)
                    return
                is_file = "accept-ranges" in headers
                if method == "HEAD":
                    if is_file:
                        # What the GET would send, minus the length it
                        # cannot know without compressing (RFC 9110 8.6).
                        _as_gzip(headers)
                        del headers["content-length"]
                        message = {**message, "headers": headers.raw}
                    passthrough = True
                    await send(message)
                    return
                start, declared = message, length
                return
            if passthrough or start is None:
                await send(message)
                return
            if kind != "http.response.body":
                # pathsend and friends: give up and send as is.
                await flush_uncompressed()
                await send(message)
                return
            body = message.get("body", b"")
            held += len(body)
            if held > min(declared, self.maximum_size):
                # More than the response declared: never hold it all.
                await flush_uncompressed()
                await send(message)
                return
            chunks.append(body)
            if message.get("more_body", False):
                return
            body = b"".join(chunks)
            chunks.clear()
            first, start = start, None
            headers = MutableHeaders(raw=first["headers"])
            packed = gzip.compress(body, compresslevel=self.compresslevel)
            # A file always goes out gzip: its HEAD already said so.
            if is_file or len(packed) < len(body):
                _as_gzip(headers)
                headers["Content-Length"] = str(len(packed))
                body = packed
            await send(first)
            await send({"type": "http.response.body", "body": body, "more_body": False})

        await self.app(scope, receive, wrapped)
