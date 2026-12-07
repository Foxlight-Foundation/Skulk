"""Forward Model Preservation controls from any node to the model-store host.

The preservation owner (private archives, capture keys, durable jobs) exists
only on the node that owns the canonical model store. Every other node used to
answer ``503 configure_model_store_on_this_host``, so a Model Preservation page
opened anywhere else was a dead end.

On a node without a local owner, this middleware sends ``/preservation``
requests to the store host's API instead:

* The caller is checked here first, with the same operator boundary the
  preservation routes use. Nothing is forwarded for a caller this node would
  refuse.
* The store host receives a direct, Origin-less request from this node over
  the cluster fabric, which its own operator boundary already admits for
  trusted-fabric peers. No credential, cookie or browser Origin is passed on.
* Forwarded requests carry :data:`HOP_HEADER`. A request with that header is
  always handled locally, so two misconfigured nodes cannot bounce a request
  between them. The header grants nothing: local handling is the default.
* Request bodies are bounded (one kit chunk plus control JSON). Responses,
  including multi-gigabyte kit downloads, stream through without buffering.

When the cluster reports no other store host, or this node has its own owner,
requests are handled locally exactly as before.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from typing import Final, cast

import anyio
import httpx
from fastapi import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from skulk.store.preservation_uploads import KIT_CHUNK_BYTES

PRESERVATION_PREFIX: Final = "/preservation"

HOP_HEADER: Final = "x-skulk-preservation-hop"
"""Marks a request one node already forwarded; never named ``x-forwarded-*``,
which the operator boundary treats as a proxied (untrusted) request."""

MAX_FORWARDED_BODY: Final = KIT_CHUNK_BYTES + 64 * 1024
"""The largest preservation request: one kit chunk, or bounded control JSON."""

REQUEST_HEADERS: Final = frozenset({"content-type", "accept", "range", "if-range"})
"""Range headers keep a multi-gigabyte kit download resumable through any node."""
RESPONSE_HEADERS: Final = frozenset(
    {
        "content-type",
        "content-length",
        "content-range",
        "accept-ranges",
        "content-disposition",
        "cache-control",
        "etag",
        "last-modified",
    }
)

FORWARD_TIMEOUT: Final = httpx.Timeout(connect=5.0, read=600.0, write=60.0, pool=5.0)
"""Controls answer quickly; a kit download may pause while the host reads disk."""


class StoreHostUnreachableError(Exception):
    """The cluster names a store host, but no address for it answers."""


ForwardTarget = Callable[[], Awaitable[str | None]]
"""Return the store host's API base URL, ``None`` to handle locally, or raise
:class:`StoreHostUnreachableError`."""


def is_preservation_path(path: str) -> bool:
    """Match ``/preservation`` and everything below it, nothing else."""
    return path == PRESERVATION_PREFIX or path.startswith(PRESERVATION_PREFIX + "/")


class PreservationForwarding:
    """ASGI middleware that sends preservation controls to the store host."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        target: ForwardTarget,
        authorize: Callable[[Request], None],
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._app = app
        self._target = target
        self._authorize = authorize
        self._transport = transport

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        raw_path = cast("object", scope.get("path", ""))
        path = raw_path if isinstance(raw_path, str) else ""
        raw_method = cast("object", scope.get("method", "GET"))
        method = raw_method if isinstance(raw_method, str) else "GET"
        if (
            scope["type"] != "http"
            or not is_preservation_path(path)
            or method.upper() == "OPTIONS"
        ):
            await self._app(scope, receive, send)
            return
        request = Request(scope, receive)
        if HOP_HEADER in request.headers:
            await self._app(scope, receive, send)
            return
        # The caller is checked before anything else, so a refused caller
        # never causes a fabric probe and always gets the ordinary refusal.
        try:
            self._authorize(request)
        except HTTPException as error:
            await _refuse(scope, receive, send, error.status_code, error.detail)
            return
        try:
            base_url = await self._target()
        except StoreHostUnreachableError:
            await _refuse(scope, receive, send, 503, "model_store_host_unreachable")
            return
        if base_url is None:
            await self._app(scope, receive, send)
            return
        if not _plain_preservation_path(path):
            await _refuse(scope, receive, send, 400, "invalid_path")
            return
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > MAX_FORWARDED_BODY:
                await _refuse(scope, receive, send, 413, "request_too_large")
                return
        await self._forward(scope, receive, send, request, base_url, bytes(body))

    async def _forward(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        request: Request,
        base_url: str,
        body: bytes,
    ) -> None:
        base = base_url.rstrip("/")
        url = base + request.url.path
        if request.url.query:
            url += "?" + request.url.query
        headers = {
            name: value
            for name, value in request.headers.items()
            if name.lower() in REQUEST_HEADERS
        }
        headers[HOP_HEADER] = "1"
        # Identity encoding keeps Content-Length true for streamed downloads.
        headers["accept-encoding"] = "identity"
        client = httpx.AsyncClient(
            transport=self._transport,
            timeout=FORWARD_TIMEOUT,
            trust_env=False,
            follow_redirects=False,
        )
        upstream: httpx.Response | None = None
        try:
            outgoing = client.build_request(
                request.method, url, content=body, headers=headers
            )
            # HTTPX normalizes the path; the store host must receive exactly a
            # preservation path, never one that resolved somewhere else.
            if not is_preservation_path(outgoing.url.path) or (
                outgoing.url.path != request.url.path
            ):
                await _refuse(scope, receive, send, 400, "invalid_path")
                return
            try:
                upstream = await client.send(outgoing, stream=True)
            except httpx.HTTPError:
                await _refuse(scope, receive, send, 503, "model_store_host_unreachable")
                return
            reply = upstream

            async def relay() -> AsyncIterator[bytes]:
                async for chunk in reply.aiter_raw():
                    yield chunk

            response_headers = {
                name: value
                for name, value in upstream.headers.items()
                if name.lower() in RESPONSE_HEADERS
            }
            raw_location = cast("str | None", upstream.headers.get("location"))
            location = _local_location(raw_location, base)
            if location is not None:
                response_headers["location"] = location
            response = StreamingResponse(
                relay(), status_code=upstream.status_code, headers=response_headers
            )
            await response(scope, receive, send)
        finally:
            # Runs on success, on a failed downstream send and on cancellation,
            # so an interrupted download never leaves the upstream open.
            with anyio.CancelScope(shield=True):
                if upstream is not None:
                    with suppress(Exception):
                        await upstream.aclose()
                await client.aclose()


def _plain_preservation_path(path: str) -> bool:
    """Refuse dot segments (also when percent-encoded) before forwarding."""
    if not is_preservation_path(path):
        return False
    return not any(segment in {".", ".."} for segment in path.split("/"))


def _local_location(location: str | None, base: str) -> str | None:
    """Keep a redirect usable: point a store-host Location at this node."""
    if not location:
        return None
    if location.startswith(base + "/"):
        location = location[len(base) :]
    if location.startswith("/") and not location.startswith("//"):
        return location if is_preservation_path(location.split("?", 1)[0]) else None
    return None


async def _refuse(
    scope: Scope, receive: Receive, send: Send, status: int, detail: object
) -> None:
    await JSONResponse({"detail": detail}, status_code=status)(scope, receive, send)
