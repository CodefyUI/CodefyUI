"""Browser-hardening response headers on every HTTP response.

Pure ASGI (not ``BaseHTTPMiddleware``) so it adds nothing to the body path
and cannot disturb the body cap's exception plumbing (see ``main.py``).

The headers, and why each is safe for this app:

* ``X-Frame-Options: SAMEORIGIN`` plus ``Content-Security-Policy:
  frame-ancestors 'self'`` -- a cross-site page must not be able to frame the
  SPA, which bootstraps its own session token and so would act with full
  authority on a click the user was tricked into (clickjacking). Same-origin
  framing stays allowed so a plugin frontend that frames one of our pages
  keeps working. Nothing else goes into the CSP: plugin frontends load as
  same-origin modules with their own inline styles and workers, and a
  script/style policy would need a per-plugin audit to avoid breaking them.
* ``X-Content-Type-Options: nosniff`` -- every static path already sends a
  correct type (``main.py`` pins the JS/CSS/JSON types even on Windows,
  whose registry can map ``.js`` to ``text/plain``), and module scripts are
  strict-MIME in browsers regardless.
* ``Referrer-Policy: same-origin`` -- a link out of the app (docs, GitHub)
  does not tell the target the local URL and port.

Headers are only added when the response does not already set them, so a
route with a stricter policy of its own keeps it.

Installed with :func:`install_outermost`, not ``add_middleware``: Starlette
keeps its ``ServerErrorMiddleware`` outside every user middleware, so a
middleware added the usual way never sees the 500 an unhandled exception
turns into, and that response went out without these headers.
"""
from __future__ import annotations

from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"SAMEORIGIN"),
    (b"content-security-policy", b"frame-ancestors 'self'"),
    (b"referrer-policy", b"same-origin"),
)


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {name.lower() for name, _ in headers}
                for name, value in SECURITY_HEADERS:
                    if name not in present:
                        headers.append((name, value))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


def install_outermost(app: Any) -> None:
    """Wrap *app*'s whole middleware stack, ``ServerErrorMiddleware``
    included, in :class:`SecurityHeadersMiddleware`.

    Starlette builds the stack on the first request from
    ``build_middleware_stack``; this wraps what that returns, so the
    middleware registered after this call is inside it too."""
    build = app.build_middleware_stack

    def build_with_headers() -> ASGIApp:
        return SecurityHeadersMiddleware(build())

    app.build_middleware_stack = build_with_headers
