"""Tests for the cross-origin state-change guard on the public API listener."""

from collections.abc import Set as AbstractSet

import httpx
import pytest
from fastapi import FastAPI
from starlette.types import ASGIApp, Receive, Scope, Send

from skulk.api.browser_origin_guard import BrowserOriginGuard
from skulk.api.operator_gateway import OPERATOR_GATEWAY_AUTHORIZED_SCOPE_KEY

SELF_HOST_NAMES: AbstractSet[str] = frozenset({"kite4", "kite4.local", "localhost"})
ALLOWED_ORIGINS: AbstractSet[str] = frozenset({"https://ui.example.test"})


def _application() -> FastAPI:
    app = FastAPI()

    @app.post("/admin/restart")
    async def restart() -> dict[str, bool]:  # pyright: ignore[reportUnusedFunction]
        return {"restarted": True}

    @app.get("/state")
    async def state() -> dict[str, bool]:  # pyright: ignore[reportUnusedFunction]
        return {"ok": True}

    app.add_middleware(
        BrowserOriginGuard,
        self_host_names=lambda: SELF_HOST_NAMES,
        allowed_origins=ALLOWED_ORIGINS,
    )
    return app


def _client(app: ASGIApp, client_host: str = "192.168.1.20") -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app, client=(client_host, 50000))
    return httpx.AsyncClient(transport=transport, base_url="http://192.168.1.10:52415")


async def _post(
    origin: str | None, *, client_host: str = "192.168.1.20"
) -> httpx.Response:
    headers = {} if origin is None else {"origin": origin}
    async with _client(_application(), client_host) as client:
        return await client.post("/admin/restart", headers=headers)


async def test_requests_without_origin_are_unaffected() -> None:
    response = await _post(None)
    assert response.status_code == 200


@pytest.mark.parametrize(
    "origin",
    [
        "https://evil.example",
        "http://evil.example:52415",
        "null",
        "file://",
        "http://203.0.113.7:52415",
    ],
)
async def test_untrusted_browser_origins_cannot_change_state(origin: str) -> None:
    response = await _post(origin)
    assert response.status_code == 403
    assert "SKULK_CORS_ALLOWED_ORIGINS" in response.json()["error"]["message"]


async def test_dns_rebound_hostname_is_refused_even_when_it_matches_host() -> None:
    async with _client(_application()) as client:
        response = await client.post(
            "/admin/restart",
            headers={
                "origin": "http://attacker.example:52415",
                "host": "attacker.example:52415",
            },
        )
    assert response.status_code == 403


@pytest.mark.parametrize(
    "origin",
    [
        "http://192.168.1.10:52415",
        "http://10.0.0.5:52415",
        "http://100.64.1.2:52415",
        "http://kite4.local:52415",
        "http://KITE4:52415",
        "https://ui.example.test",
        "https://ui.example.test/",
    ],
)
async def test_dashboard_and_allowlisted_origins_are_admitted(origin: str) -> None:
    response = await _post(origin)
    assert response.status_code == 200


async def test_loopback_origin_requires_a_loopback_peer() -> None:
    assert (
        await _post("http://localhost:52415", client_host="192.168.1.20")
    ).status_code == 403
    assert (
        await _post("http://127.0.0.1:52415", client_host="127.0.0.1")
    ).status_code == 200


async def test_safe_methods_are_never_inspected() -> None:
    async with _client(_application()) as client:
        response = await client.get(
            "/state", headers={"origin": "https://evil.example"}
        )
    assert response.status_code == 200


async def test_gateway_authorized_requests_follow_gateway_scopes() -> None:
    inner = _application()

    async def authorize(scope: Scope, receive: Receive, send: Send) -> None:
        await inner(
            {**scope, OPERATOR_GATEWAY_AUTHORIZED_SCOPE_KEY: True}, receive, send
        )

    async with _client(authorize) as client:
        response = await client.post(
            "/admin/restart", headers={"origin": "https://evil.example"}
        )
    assert response.status_code == 200
