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
  by chunk; a ranged ``206`` and a large download are left alone. The body
  is collected first because ``BaseHTTPMiddleware`` (the auth and Host
  guards) re-sends every response in chunks;
- only an allow-listed content type (JSON, HTML, CSS, JavaScript, SVG,
  plain text) at or above ``minimum_size`` bytes;
- never when the response already carries ``Content-Encoding``, and never
  when the request did not offer ``gzip``;
- never for a loopback client. On ``127.0.0.1`` the bytes cost nothing to
  move and compressing ``GET /api/nodes`` (about 300 KB) costs several
  milliseconds, so compression only pays when the editor is reached over a
  network (a non-loopback bind).

Level 1: on the node list it gets a quarter of the size for a fraction of
the CPU of level 6 or 9 (measured in the round-7 performance report).
"""

from __future__ import annotations

import gzip

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

COMPRESSIBLE_TYPES = (
    "application/json",
    "application/javascript",
    "text/javascript",
    "text/html",
    "text/css",
    "text/plain",
    "image/svg+xml",
)

#: Largest declared body held in memory to compress (8 MiB).
MAXIMUM_SIZE = 8 * 1024 * 1024

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def _is_loopback(scope: Scope) -> bool:
    client = scope.get("client")
    if not client:
        # No peer recorded (in-process test transports): treat as local.
        return True
    host = str(client[0])
    return host in _LOOPBACK or host.startswith("127.") or host == "::ffff:127.0.0.1"


class JsonGZipMiddleware:
    def __init__(self, app: ASGIApp, minimum_size: int = 1024,
                 compresslevel: int = 1, skip_loopback: bool = True,
                 maximum_size: int = MAXIMUM_SIZE) -> None:
        self.app = app
        self.minimum_size = minimum_size
        self.maximum_size = maximum_size
        self.compresslevel = compresslevel
        self.skip_loopback = skip_loopback

    def _eligible(self, message: Message) -> bool:
        if message.get("status", 200) != 200:
            return False
        headers = Headers(raw=message.get("headers", []))
        if "content-encoding" in headers:
            return False
        if not headers.get("content-type", "").lower().startswith(COMPRESSIBLE_TYPES):
            return False
        try:
            length = int(headers.get("content-length", ""))
        except ValueError:
            # No declared length: a stream. Never buffered.
            return False
        return self.minimum_size <= length <= self.maximum_size

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or (self.skip_loopback and _is_loopback(scope)):
            await self.app(scope, receive, send)
            return
        accepts = Headers(scope=scope).get("accept-encoding", "")
        if "gzip" not in accepts.lower():
            await self.app(scope, receive, send)
            return

        start: Message | None = None
        chunks: list[bytes] = []
        passthrough = False

        async def wrapped(message: Message) -> None:
            nonlocal start, passthrough
            kind = message["type"]
            if kind == "http.response.start":
                if self._eligible(message):
                    start = message
                else:
                    passthrough = True
                    await send(message)
                return
            if passthrough or start is None:
                await send(message)
                return
            if kind != "http.response.body":
                # pathsend and friends: give up and send as is.
                first, start = start, None
                passthrough = True
                await send(first)
                if chunks:
                    await send({"type": "http.response.body",
                                "body": b"".join(chunks), "more_body": True})
                await send(message)
                return
            chunks.append(message.get("body", b""))
            if message.get("more_body", False):
                return
            # The declared length bounds what is held here (maximum_size).
            body = b"".join(chunks)
            first, start = start, None
            headers = MutableHeaders(raw=first["headers"])
            headers.add_vary_header("Accept-Encoding")
            packed = gzip.compress(body, compresslevel=self.compresslevel)
            if len(packed) < len(body):
                headers["Content-Encoding"] = "gzip"
                headers["Content-Length"] = str(len(packed))
                if "etag" in headers and not headers["etag"].startswith("W/"):
                    # The bytes differ from the identity representation.
                    headers["ETag"] = "W/" + headers["etag"]
                body = packed
            await send(first)
            await send({"type": "http.response.body", "body": body, "more_body": False})

        await self.app(scope, receive, wrapped)
