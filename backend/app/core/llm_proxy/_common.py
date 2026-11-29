"""Shared helpers for provider adapters.

This module centralises constants and utilities used by more than one
adapter so callers import from a single authoritative location.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import zlib
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger("app.llm_proxy")

#: Seconds to connect to an upstream.
CONNECT_TIMEOUT_S = 10.0
#: Seconds an upstream may go without sending anything, by provider. A local
#: model that thinks before it answers (Ollama with a reasoning model) can be
#: silent for minutes on a cold start, so ``custom`` waits longer.
DEFAULT_READ_TIMEOUT_S = 120.0
CUSTOM_READ_TIMEOUT_S = 600.0
#: Overrides the read timeout for every provider, in seconds.
READ_TIMEOUT_ENV = "CODEFYUI_LLM_READ_TIMEOUT"

# Kept for callers that imported it: the default provider's timeout.
TIMEOUT = httpx.Timeout(CONNECT_TIMEOUT_S, read=DEFAULT_READ_TIMEOUT_S)


def read_timeout(provider: str) -> float:
    """The read timeout for *provider*: ``CODEFYUI_LLM_READ_TIMEOUT`` when it
    is a positive number of seconds, else 600 for ``custom`` and 120 for the
    rest. Read on every request, so a changed setting needs no restart."""
    raw = os.environ.get(READ_TIMEOUT_ENV, "").strip()
    if raw:
        try:
            value = float(raw)
        except ValueError:
            value = 0.0
        if value > 0:
            return value
        logger.warning("%s=%r is not a positive number of seconds; using the default",
                       READ_TIMEOUT_ENV, raw)
    return CUSTOM_READ_TIMEOUT_S if provider == "custom" else DEFAULT_READ_TIMEOUT_S


#: Shown of an upstream's error body, in characters.
ERROR_BODY_CHARS = 500
#: Most of an upstream's error body read: enough bytes for
#: :data:`ERROR_BODY_CHARS` characters of UTF-8, and no more.
MAX_ERROR_BODY_BYTES = 4 * ERROR_BODY_CHARS
#: Most of a model listing read (OpenRouter's, the largest, is ~1 MB).
MAX_MODELS_BODY_BYTES = 8 * 1024 * 1024
#: Seconds an error body may take to arrive in all: the read timeout bounds
#: one wait between chunks, not a trickle of small ones.
ERROR_BODY_DEADLINE_S = 10.0
#: The same for a whole model listing.
MODELS_BODY_DEADLINE_S = 30.0


class BodyDeadlineExceeded(httpx.ReadTimeout):
    """The upstream kept the body coming for longer than the deadline;
    ``partial`` is what had arrived."""

    def __init__(self, message: str, partial: bytes = b"") -> None:
        super().__init__(message)
        self.partial = partial


class _BoundedDecoder:
    """``Content-Encoding`` undone with a cap on what each step produces.

    httpx's own decoder inflates a whole network chunk at once, so a few
    kilobytes of gzip become tens of megabytes in memory before any cap can
    look at them. Reading raw bytes and inflating with ``max_length`` keeps
    what is held to the cap. ``deflate`` is tried as zlib, then raw, as
    httpx does; any other encoding is refused as a decoding error."""

    def __init__(self, encoding: str) -> None:
        names = [e.strip().lower() for e in encoding.split(",") if e.strip()]
        names = [n for n in names if n != "identity"]
        if not names:
            self._z = None
        elif names == ["gzip"] or names == ["x-gzip"]:
            self._z = zlib.decompressobj(16 + zlib.MAX_WBITS)
        elif names == ["deflate"]:
            self._z = zlib.decompressobj()
            self._first = True
        else:
            raise httpx.DecodingError(
                f"unsupported Content-Encoding {encoding!r} on a capped read")
        self._deflate = names == ["deflate"]
        self._pending = b""

    def feed(self, data: bytes, room: int) -> bytes:
        """Up to *room* decoded bytes, from *data* and what was left over."""
        if self._z is None:
            return data
        data = self._pending + data
        try:
            out = self._z.decompress(data, room)
        except zlib.error as exc:
            if self._deflate and self._first:
                self._z = zlib.decompressobj(-zlib.MAX_WBITS)
                self._first = False
                return self.feed(data, room)
            raise httpx.DecodingError(str(exc)) from exc
        if self._deflate:
            self._first = False
        self._pending = self._z.unconsumed_tail
        return out


async def read_capped(resp: httpx.Response, limit: int, *,
                      deadline: float | None = None,
                      enough: Callable[[bytes], bool] | None = None,
                      ) -> tuple[bytes, bool]:
    """At most *limit* bytes of a streamed *resp*, and whether it had more.

    A custom endpoint is whatever the user pointed at, so an endless or
    huge body must not be read whole into this server's memory, and a
    compressed one must not be inflated whole either: the bytes held stay
    within *limit* plus one network chunk of compressed input. With
    *deadline*, :class:`BodyDeadlineExceeded` after that many seconds in
    all. With *enough*, stop as soon as it holds for what was read (the
    second value is then False)."""
    try:
        # A body httpx already holds (a response built from bytes, as a
        # mock transport makes) is decoded already; cap what is returned.
        held = resp.content
    except httpx.ResponseNotRead:
        pass
    else:
        return held[:limit], len(held) > limit
    decoder = _BoundedDecoder(resp.headers.get("content-encoding", ""))
    buf = bytearray()

    async def pump() -> bool:
        async for chunk in resp.aiter_raw():
            while True:
                room = limit + 1 - len(buf)
                buf.extend(decoder.feed(chunk, room)[:room])
                if len(buf) > limit:
                    return True
                if not decoder._pending:
                    break
                chunk = b""
            if enough is not None and enough(bytes(buf)):
                return False
        return False

    if deadline is None:
        more = await pump()
    else:
        try:
            more = await asyncio.wait_for(pump(), deadline)
        except asyncio.TimeoutError:
            raise BodyDeadlineExceeded(
                f"the body took longer than {deadline:g} seconds",
                bytes(buf[:limit])) from None
    return bytes(buf[:limit]), more


async def error_body(resp: httpx.Response) -> str:
    """The first 500 characters of a non-200 streamed response's body: what
    arrived within :data:`ERROR_BODY_DEADLINE_S` seconds, read no further
    than those characters need."""
    try:
        raw, _ = await read_capped(
            resp, MAX_ERROR_BODY_BYTES, deadline=ERROR_BODY_DEADLINE_S,
            enough=lambda b: len(b.decode("utf-8", "replace")) > ERROR_BODY_CHARS)
    except BodyDeadlineExceeded as exc:
        raw = exc.partial
    except httpx.DecodingError:
        return "(the error body could not be decoded)"
    return raw.decode("utf-8", "replace")[:ERROR_BODY_CHARS]


def timeout_for(provider: str) -> httpx.Timeout:
    return httpx.Timeout(CONNECT_TIMEOUT_S, read=read_timeout(provider))


def _host_of(exc: httpx.HTTPError) -> str:
    try:
        url = exc.request.url
    except RuntimeError:
        return "the endpoint"
    parts = urlsplit(str(url))
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return f"{parts.hostname}:{port}" if parts.hostname else "the endpoint"


def describe_failure(exc: httpx.HTTPError, provider: str) -> str:
    """``<ExceptionClass>: <a plain sentence>`` -- never empty.

    ``str(httpx.ReadTimeout())`` is the empty string, which is how a user
    once read "upstream request failed: " and nothing after it.
    """
    name = type(exc).__name__
    detail = str(exc).strip()
    if isinstance(exc, BodyDeadlineExceeded):
        sentence = f"the endpoint's answer did not finish ({detail})"
        detail = ""
    elif isinstance(exc, httpx.ReadTimeout):
        sentence = (f"the endpoint sent no data for {read_timeout(provider):g} seconds "
                    f"(set {READ_TIMEOUT_ENV} to wait longer)")
    elif isinstance(exc, httpx.ConnectTimeout):
        sentence = f"could not connect to {_host_of(exc)} within {CONNECT_TIMEOUT_S:g} seconds"
    elif isinstance(exc, httpx.ConnectError):
        sentence = f"cannot reach {_host_of(exc)}"
    elif isinstance(exc, httpx.WriteTimeout):
        sentence = "sending the request to the endpoint timed out"
    elif isinstance(exc, httpx.PoolTimeout):
        sentence = "no connection to the endpoint became free in time"
    elif isinstance(exc, httpx.RemoteProtocolError):
        sentence = "the endpoint closed the connection in the middle of the response"
    elif isinstance(exc, httpx.ReadError):
        sentence = "the connection to the endpoint broke while reading the response"
    else:
        sentence = "the request to the endpoint failed"
    if detail and detail not in sentence:
        sentence = f"{sentence} ({detail})"
    return f"{name}: {sentence}"


def upstream_failure(exc: httpx.HTTPError, provider: str, model: str) -> str:
    """The ``error`` event message for *exc*, logged once with the provider
    and model -- never the key, the URL's query or the conversation."""
    logger.warning("LLM upstream request failed: %s (provider=%s, model=%s)",
                   type(exc).__name__, provider, model)
    return f"upstream request failed: {describe_failure(exc, provider)}"


def should_retry(exc: httpx.HTTPError, *, received: bool, attempt: int) -> bool:
    """Retry once on a transport error before ANY byte of the response
    arrived (a dropped keep-alive connection, a refused connect while a
    local server restarts). Never after data arrived, which would repeat
    output, and never on a timeout, which would double a long wait."""
    return (attempt == 0 and not received
            and isinstance(exc, httpx.TransportError)
            and not isinstance(exc, httpx.TimeoutException))


def parse_tool_args(raw: str) -> dict[str, Any]:
    """Parse a JSON string of tool-call arguments into a dict.

    Returns an empty dict for empty input and a ``{"__parse_error__": raw}``
    sentinel when the string is not valid JSON or not a JSON object -- so
    callers always receive a dict without raising.
    """
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"__parse_error__": raw}
    except json.JSONDecodeError:
        return {"__parse_error__": raw}


def content_to_text(content: Any) -> str:
    """Flatten string or multimodal message content into provider-safe text."""
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if not isinstance(content, list):
        return str(content)

    parts: list[str] = []
    for part in content:
        if isinstance(part, dict):
            ptype = part.get("type")
            if ptype == "text":
                text = part.get("text", "")
                if text:
                    parts.append(str(text))
            elif ptype == "image_url":
                parts.append("[image]")
            else:
                parts.append(json.dumps(part, ensure_ascii=False, default=str))
        else:
            parts.append(str(part))
    return "\n".join(p for p in parts if p)


def data_url_to_anthropic_source(url: str) -> dict[str, str] | None:
    """Convert a data:image/... URL into Anthropic's base64 image source."""
    if not url.startswith("data:") or ";base64," not in url:
        return None
    header, data = url[5:].split(",", 1)
    media_type = header.split(";", 1)[0] or "image/png"
    if not media_type.startswith("image/") or not data:
        return None
    return {"type": "base64", "media_type": media_type, "data": data}


def content_to_anthropic_blocks(content: Any) -> str | list[dict[str, Any]]:
    """Map OpenAI-style content parts to Anthropic Messages content blocks."""
    if not isinstance(content, list):
        return content_to_text(content)

    blocks: list[dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            text = str(part)
            if text:
                blocks.append({"type": "text", "text": text})
            continue

        ptype = part.get("type")
        if ptype == "text":
            text = str(part.get("text", ""))
            if text:
                blocks.append({"type": "text", "text": text})
        elif ptype == "image_url":
            image_url = part.get("image_url") or {}
            url = image_url.get("url") if isinstance(image_url, dict) else None
            source = data_url_to_anthropic_source(str(url or ""))
            if source is not None:
                blocks.append({"type": "image", "source": source})
            else:
                blocks.append({"type": "text", "text": "[unsupported image URL]"})
        else:
            blocks.append({
                "type": "text",
                "text": json.dumps(part, ensure_ascii=False, default=str),
            })
    return blocks or ""
