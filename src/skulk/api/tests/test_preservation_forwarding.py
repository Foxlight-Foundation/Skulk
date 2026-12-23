"""Model Preservation opened on any node reaches the store host's owner."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import anyio
import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from starlette.types import Message, Receive, Scope, Send

from skulk.api.main import API
from skulk.api.preservation import create_preservation_router
from skulk.api.preservation_forwarding import (
    HOP_HEADER,
    MAX_FORWARDED_BODY,
    PreservationForwarding,
    StoreHostUnreachableError,
)
from skulk.shared.models.remote_code_approval import trusted_fabric_mutation_allowed
from skulk.shared.topology import Topology
from skulk.shared.types.artifact_inventory import NodeArtifactInventory
from skulk.shared.types.common import NodeId
from skulk.shared.types.state import State
from skulk.store.preservation_host import PreservationHost
from skulk.store.preservation_journal import PreservationHostError

STORE_URL = "http://100.88.129.94:52415"


def store_host_app(seen: list[dict[str, object]], kit: Path | None = None) -> FastAPI:
    """Stand in for the store host: its real operator check, then echo."""
    app = FastAPI()

    @app.get("/preservation/kit-file")
    async def kit_file(  # pyright: ignore[reportUnusedFunction]
        request: Request,
    ) -> FileResponse:
        API.require_preservation_operator(request)
        assert kit is not None
        return FileResponse(kit, filename="a.foxkit")

    @app.api_route("/preservation/{rest:path}", methods=["GET", "POST", "PUT"])
    async def owner(  # pyright: ignore[reportUnusedFunction]
        request: Request, rest: str
    ) -> Response:
        API.require_preservation_operator(request)
        body = await request.body()
        seen.append(
            {
                "method": request.method,
                "path": request.url.path,
                "query": request.url.query,
                "hop": request.headers.get(HOP_HEADER),
                "origin": request.headers.get("origin"),
                "cookie": request.headers.get("cookie"),
                "body": body,
            }
        )
        if rest.startswith("kits/"):
            return Response(
                b"k" * 10_000,
                media_type="application/octet-stream",
                headers={"Content-Disposition": 'attachment; filename="a.foxkit"'},
            )
        if rest == "moved":
            return RedirectResponse(STORE_URL + "/preservation/library", 307)
        if rest == "jobs":
            return JSONResponse({"job_id": "j"}, status_code=202)
        return JSONResponse({"rest": rest, "size": len(body)})

    return app


async def no_owner() -> PreservationHost:
    raise PreservationHostError("configure_model_store_on_this_host")


def this_node(
    target: Callable[[], Awaitable[str | None]],
    upstream: httpx.AsyncBaseTransport,
) -> FastAPI:
    """A node without its own owner, with forwarding installed as in API."""
    app = FastAPI()
    app.include_router(
        create_preservation_router(no_owner, API.require_preservation_operator)
    )

    @app.get("/state")
    async def state() -> dict[str, str]:  # pyright: ignore[reportUnusedFunction]
        return {"ok": "yes"}

    app.add_middleware(
        PreservationForwarding,
        target=target,
        authorize=API.require_preservation_operator,
        transport=upstream,
    )
    return app


async def store_is_remote() -> str | None:
    return STORE_URL


def client_for(app: FastAPI, address: str = "127.0.0.1") -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(address, 4000)),
        base_url="http://localhost:52415",
    )


def upstream_from(
    seen: list[dict[str, object]], kit: Path | None = None
) -> httpx.AsyncBaseTransport:
    # The store host sees this node as a direct Tailscale (CGNAT) peer.
    return httpx.ASGITransport(
        app=store_host_app(seen, kit), client=("100.108.198.107", 51000)
    )


@pytest.mark.asyncio
async def test_controls_reach_the_store_host_with_status_and_body() -> None:
    seen: list[dict[str, object]] = []
    app = this_node(store_is_remote, upstream_from(seen))
    async with client_for(app) as client:
        page = await client.get(
            "/preservation/library?offset=4", headers={"Cookie": "session=secret"}
        )
        submitted = await client.post(
            "/preservation/jobs", json={"plan_id": "p", "operation_id": "o"}
        )
        chunk = await client.put(
            "/preservation/kit-uploads/u?offset=0",
            content=b"x" * 1024,
            headers={"Content-Type": "application/octet-stream"},
        )
    assert page.status_code == 200 and page.json() == {"rest": "library", "size": 0}
    assert submitted.status_code == 202 and submitted.json() == {"job_id": "j"}
    assert chunk.json() == {"rest": "kit-uploads/u", "size": 1024}
    assert [entry["query"] for entry in seen] == ["offset=4", "", "offset=0"]
    assert all(entry["hop"] == "1" for entry in seen)
    assert all(entry["origin"] is None and entry["cookie"] is None for entry in seen)


@pytest.mark.asyncio
async def test_a_kit_download_streams_through_with_its_headers() -> None:
    seen: list[dict[str, object]] = []
    app = this_node(store_is_remote, upstream_from(seen))
    async with client_for(app) as client:
        reply = await client.get("/preservation/kits/" + "a" * 64)
    assert reply.status_code == 200
    assert reply.content == b"k" * 10_000
    assert reply.headers["content-length"] == "10000"
    assert reply.headers["content-disposition"] == 'attachment; filename="a.foxkit"'


@pytest.mark.asyncio
async def test_a_kit_download_resumes_through_another_node(tmp_path: Path) -> None:
    kit = tmp_path / "a.foxkit"
    kit.write_bytes(bytes(range(256)) * 40)
    app = this_node(store_is_remote, upstream_from([], kit))
    async with client_for(app) as client:
        reply = await client.get(
            "/preservation/kit-file", headers={"Range": "bytes=1000-1099"}
        )
    assert reply.status_code == 206
    assert reply.content == kit.read_bytes()[1000:1100]
    assert reply.headers["content-range"] == f"bytes 1000-1099/{256 * 40}"
    assert reply.headers["accept-ranges"] == "bytes"


@pytest.mark.asyncio
async def test_a_caller_this_node_refuses_is_never_forwarded() -> None:
    seen: list[dict[str, object]] = []
    app = this_node(store_is_remote, upstream_from(seen))
    async with client_for(app, address="8.8.8.8") as client:
        reply = await client.get("/preservation/library")
    assert reply.status_code == 403
    assert seen == []


@pytest.mark.asyncio
async def test_a_forwarded_request_is_never_forwarded_again() -> None:
    seen: list[dict[str, object]] = []
    app = this_node(store_is_remote, upstream_from(seen))
    async with client_for(app) as client:
        reply = await client.get("/preservation/library", headers={HOP_HEADER: "1"})
    assert reply.status_code == 503
    assert reply.json() == {"detail": "configure_model_store_on_this_host"}
    assert seen == []


@pytest.mark.asyncio
async def test_without_a_remote_store_host_requests_stay_local() -> None:
    async def local() -> str | None:
        return None

    seen: list[dict[str, object]] = []
    app = this_node(local, upstream_from(seen))
    async with client_for(app) as client:
        reply = await client.get("/preservation/library")
        other = await client.get("/state")
    assert reply.status_code == 503
    assert reply.json() == {"detail": "configure_model_store_on_this_host"}
    assert other.json() == {"ok": "yes"}
    assert seen == []


@pytest.mark.asyncio
async def test_an_unreachable_store_host_is_named_as_such() -> None:
    async def unreachable() -> str | None:
        raise StoreHostUnreachableError("store")

    seen: list[dict[str, object]] = []
    app = this_node(unreachable, upstream_from(seen))
    async with client_for(app) as client:
        reply = await client.get("/preservation/library")
    assert reply.status_code == 503
    assert reply.json() == {"detail": "model_store_host_unreachable"}


@pytest.mark.asyncio
async def test_a_failed_connection_is_named_as_unreachable() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    app = this_node(store_is_remote, httpx.MockTransport(refuse))
    async with client_for(app) as client:
        reply = await client.post("/preservation/jobs", json={})
    assert reply.status_code == 503
    assert reply.json() == {"detail": "model_store_host_unreachable"}


@pytest.mark.asyncio
async def test_an_oversized_body_is_refused_before_forwarding() -> None:
    seen: list[dict[str, object]] = []
    app = this_node(store_is_remote, upstream_from(seen))
    async with client_for(app) as client:
        reply = await client.put(
            "/preservation/kit-uploads/u?offset=0",
            content=b"x" * (MAX_FORWARDED_BODY + 1),
            headers={"Content-Type": "application/octet-stream"},
        )
    assert reply.status_code == 413
    assert seen == []


@pytest.mark.asyncio
async def test_lookalike_paths_are_not_forwarded() -> None:
    seen: list[dict[str, object]] = []
    app = this_node(store_is_remote, upstream_from(seen))
    async with client_for(app) as client:
        reply = await client.get("/preservationx")
    assert reply.status_code == 404
    assert seen == []


def inventory(store_host: bool) -> NodeArtifactInventory:
    return NodeArtifactInventory(artifacts=[], store_host=store_host, truncated=False)


class FakeApi:
    """Only what the store-host lookup reads from the API."""

    def __init__(
        self,
        readings: dict[NodeId, NodeArtifactInventory],
        url: str | None = STORE_URL,
        *,
        local_owner: bool = False,
        members: tuple[str, ...] = (),
    ) -> None:
        self.node_id = NodeId("this-node")
        self._preservation_provider = no_owner if local_owner else None
        self._telemetry_view = SimpleNamespace(node_artifact_inventories=readings)
        self._preservation_forward_cache: tuple[NodeId, str, float] | None = None
        topology = Topology()
        for node_id in members:
            topology.add_node(NodeId(node_id))
        self.state = State(topology=topology)
        self.url = url
        self.probes = 0

    async def _preservation_peer_url_for(self, node_id: NodeId) -> str | None:
        self.probes += 1
        return self.url


async def forward_url(api: FakeApi) -> str | None:
    return await API._preservation_forward_url(cast(API, cast(object, api)))  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_the_store_host_is_the_node_that_reports_owning_the_store() -> None:
    api = FakeApi(
        {
            NodeId("worker"): inventory(False),
            NodeId("store"): inventory(True),
            NodeId("this-node"): inventory(False),
        }
    )
    assert await forward_url(api) == STORE_URL
    assert await forward_url(api) == STORE_URL
    assert api.probes == 1


@pytest.mark.asyncio
async def test_a_node_with_its_own_owner_never_forwards() -> None:
    api = FakeApi({NodeId("store"): inventory(True)}, local_owner=True)
    assert await forward_url(api) is None
    assert api.probes == 0


@pytest.mark.asyncio
async def test_no_or_ambiguous_store_host_stays_local() -> None:
    assert await forward_url(FakeApi({NodeId("w"): inventory(False)})) is None
    claims = {NodeId("a"): inventory(True), NodeId("b"): inventory(True)}
    assert await forward_url(FakeApi(claims)) is None
    assert await forward_url(FakeApi(claims, members=("a", "b"))) is None


@pytest.mark.asyncio
async def test_a_store_host_that_left_before_joining_does_not_hide_the_real_one() -> (
    None
):
    api = FakeApi(
        {NodeId("stopped-early"): inventory(True), NodeId("store"): inventory(True)},
        members=("store", "this-node"),
    )
    assert await forward_url(api) == STORE_URL
    assert api._preservation_forward_cache is not None  # pyright: ignore[reportPrivateUsage]
    assert api._preservation_forward_cache[0] == NodeId("store")  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_a_store_host_without_an_answering_address_is_unreachable() -> None:
    api = FakeApi({NodeId("store"): inventory(True)}, url=None)
    with pytest.raises(StoreHostUnreachableError):
        await forward_url(api)


@pytest.mark.parametrize(
    ("address", "admitted"),
    [
        ("100.88.129.94", True),
        ("192.168.1.20", True),
        ("10.0.0.4", True),
        ("169.254.12.34", False),
        ("fd7a:115c:a1e0::5", False),
        ("8.8.8.8", False),
    ],
)
def test_forwarding_resolves_only_addresses_the_store_host_admits(
    address: str, admitted: bool
) -> None:
    # The same policy the store host applies to the forwarded request's source.
    assert trusted_fabric_mutation_allowed(address, None) is admitted


@pytest.mark.asyncio
async def test_a_refused_caller_causes_no_store_host_lookup() -> None:
    lookups = 0

    async def unreachable() -> str | None:
        nonlocal lookups
        lookups += 1
        raise StoreHostUnreachableError("store")

    app = this_node(unreachable, upstream_from([]))
    async with client_for(app, address="8.8.8.8") as client:
        reply = await client.get("/preservation/library")
    assert reply.status_code == 403
    assert lookups == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    [
        "/preservation/%2e%2e/v1/chat/completions",
        "/preservation/%2E%2E/state",
        "/preservation/%2e/library",
    ],
)
async def test_a_path_that_resolves_elsewhere_is_never_forwarded(path: str) -> None:
    seen: list[dict[str, object]] = []
    app = this_node(store_is_remote, upstream_from(seen))
    async with client_for(app) as client:
        reply = await client.get(path)
    assert reply.status_code == 400
    assert reply.json() == {"detail": "invalid_path"}
    assert seen == []


@pytest.mark.asyncio
async def test_a_store_host_redirect_points_back_at_this_node() -> None:
    app = this_node(store_is_remote, upstream_from([]))
    async with client_for(app) as client:
        reply = await client.get("/preservation/moved")
    assert reply.status_code == 307
    assert reply.headers["location"] == "/preservation/library"


@pytest.mark.asyncio
async def test_the_upstream_closes_when_the_reply_cannot_be_delivered() -> None:
    closed: list[str] = []

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"x" * 10

        async def aclose(self) -> None:
            closed.append("upstream")

    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=Body())

    async def target() -> str | None:
        return STORE_URL

    async def unused(scope: Scope, receive: Receive, send: Send) -> None:
        raise AssertionError("not reached")

    middleware = PreservationForwarding(
        unused,
        target=target,
        authorize=API.require_preservation_operator,
        transport=httpx.MockTransport(answer),
    )

    delivered = False

    async def receive() -> Message:
        # One request, then wait like a real server until the client leaves.
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await anyio.sleep_forever()
        raise AssertionError("unreachable")

    async def broken_send(message: Message) -> None:
        raise OSError("client went away")

    scope: Scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/preservation/kits/" + "a" * 64,
        "raw_path": b"/preservation/kits/" + b"a" * 64,
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"localhost:52415")],
        "client": ("127.0.0.1", 4000),
        "server": ("127.0.0.1", 52415),
    }
    # Starlette may surface the send failure inside an exception group.
    with anyio.fail_after(10), pytest.raises((OSError, BaseExceptionGroup)):
        await middleware(scope, receive, broken_send)
    assert closed == ["upstream"]
