"""Browser-facing HTTP hardening (round 7, sec-http).

* ``GET /api/auth/bootstrap`` hands out the session token, which unlocks
  every write (plugin installs included). The default ``CORS_ORIGINS`` lists
  ``http://localhost:3000`` / ``5173`` / ``5174`` for the Vite dev server, so
  before this change ANY page served on one of those ports -- an unrelated
  local app, or an XSS inside one -- could ``fetch()`` the token cross-origin
  and read it. The SPA only ever calls the endpoint with a relative URL, so
  the endpoint now answers same-origin requests only.
* Every response carries anti-clickjacking, nosniff and referrer headers.
* Token-bearing responses are ``Cache-Control: no-store``.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

BOOT = "/api/auth/bootstrap"


def _client() -> TestClient:
    return TestClient(app, base_url="http://localhost:8000")


# ── bootstrap: cross-origin reads refused ──────────────────────────────


def test_bootstrap_refuses_a_cross_origin_page_on_an_allowed_cors_origin():
    """The exploit: a page on http://localhost:3000 (in CORS_ORIGINS by
    default) reads the token. Modern browsers label it same-site (ports do
    not count toward the site), so Sec-Fetch-Site alone says same-site."""
    with _client() as client:
        resp = client.get(BOOT, headers={
            "Origin": "http://localhost:3000",
            "Sec-Fetch-Site": "same-site",
            "Sec-Fetch-Mode": "cors",
        })
    assert resp.status_code == 403
    assert "token" not in resp.json()


def test_bootstrap_refuses_a_foreign_origin_without_fetch_metadata():
    """An older browser that sends no Sec-Fetch-* still sends Origin on a
    cross-origin fetch; that alone must be enough to refuse."""
    with _client() as client:
        for origin in ("http://localhost:3000", "http://localhost.evil.com",
                       "null"):
            resp = client.get(BOOT, headers={"Origin": origin})
            assert resp.status_code == 403, origin


def test_bootstrap_fallback_compares_the_whole_origin():
    """Without fetch metadata the Origin is compared as scheme, host and
    port: an https page on the same host:port is another origin (it was
    compared by host alone), and a malformed Origin is a 403, not a 500."""
    with _client() as client:
        for origin in ("https://localhost:8000", "http://localhost:8000/x",
                       "http://user@localhost:8000", "http://[", "http://localhost:99999",
                       "ftp://localhost:8000", "http://LOCALHOST:8001"):
            resp = client.get(BOOT, headers={"Origin": origin})
            assert resp.status_code == 403, origin
        same = client.get(BOOT, headers={"Origin": "http://LocalHost:8000"})
        assert same.status_code == 200
    with TestClient(app, base_url="http://localhost") as client:
        default_port = client.get(BOOT, headers={"Origin": "http://localhost:80"})
    assert default_port.status_code == 200


def test_bootstrap_refuses_cross_site_fetch_metadata():
    with _client() as client:
        resp = client.get(BOOT, headers={"Sec-Fetch-Site": "cross-site"})
    assert resp.status_code == 403


def test_bootstrap_still_serves_the_same_origin_spa_and_the_cli():
    with _client() as client:
        # The SPA: a same-origin fetch, as Chrome / Firefox / Safari send it.
        spa = client.get(BOOT, headers={"Sec-Fetch-Site": "same-origin",
                                        "Sec-Fetch-Mode": "cors"})
        # Typed into the address bar.
        typed = client.get(BOOT, headers={"Sec-Fetch-Site": "none"})
        # curl / the CLI / a test: no browser metadata at all.
        cli = client.get(BOOT)
        # A browser that also sends a same-origin Origin header.
        same = client.get(BOOT, headers={"Origin": "http://localhost:8000"})
    for resp in (spa, typed, cli, same):
        assert resp.status_code == 200, resp.text
        assert resp.json()["token"]


def test_bootstrap_through_the_vite_dev_proxy_still_works():
    """`pnpm dev`: the browser fetches http://localhost:5173/api/... (same
    origin), Vite forwards it with Host rewritten to the backend and the
    browser's Sec-Fetch-Site: same-origin passed through."""
    with _client() as client:
        resp = client.get(BOOT, headers={"Sec-Fetch-Site": "same-origin",
                                         "Origin": "http://localhost:5173"})
    assert resp.status_code == 200


def test_bootstrap_is_not_cacheable():
    with _client() as client:
        resp = client.get(BOOT)
    assert "no-store" in resp.headers.get("cache-control", "")
