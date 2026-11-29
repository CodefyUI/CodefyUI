"""Anti-clickjacking, nosniff and referrer headers on every HTTP response
(round 7, sec-http). See ``app/core/security_headers.py``."""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def _client() -> TestClient:
    return TestClient(app, base_url="http://localhost:8000")


# ── response headers on every response ────────────────────────────────


def test_api_responses_carry_security_headers():
    with _client() as client:
        for resp in (client.get("/api/health"),
                     client.get("/api/definitely-not-a-route"),
                     client.post("/api/nodes/reload")):  # 403, no token
            h = resp.headers
            assert h.get("x-content-type-options") == "nosniff", resp.url
            assert h.get("x-frame-options") == "SAMEORIGIN", resp.url
            assert "frame-ancestors 'self'" in h.get(
                "content-security-policy", ""), resp.url
            assert h.get("referrer-policy") == "same-origin", resp.url


def test_a_refused_host_also_carries_security_headers():
    with TestClient(app, base_url="http://attacker.example") as client:
        resp = client.get("/api/health")
    assert resp.status_code == 421
    assert resp.headers.get("x-frame-options") == "SAMEORIGIN"


def test_route_set_headers_are_not_overwritten():
    """setdefault semantics: a route that sets its own CSP keeps it."""
    from app.core.security_headers import SecurityHeadersMiddleware

    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-security-policy",
                                 b"default-src 'none'")]})
        await send({"type": "http.response.body", "body": b""})

    from starlette.applications import Starlette
    from starlette.routing import Mount

    wrapped = Starlette(routes=[Mount("/", app=SecurityHeadersMiddleware(inner))])
    with TestClient(wrapped) as client:
        resp = client.get("/")
    assert resp.headers["content-security-policy"] == "default-src 'none'"
    assert resp.headers["x-content-type-options"] == "nosniff"
