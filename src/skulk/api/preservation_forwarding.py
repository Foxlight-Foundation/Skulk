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
from typing import Final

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
        if (
            scope["type"] != "http"
            or not is_preservation_path(str(scope.get("path", "")))
            or str(scope.get("method", "GET")).upper() == "OPTIONS"
        ):
            await self._app(scope, receive, send)
            return
        request = Request(scope, receive)
        if HOP_HEADER in request.headers:
            await self._app(scope, receive, send)
            return
        try:
            base_url = await self._target()
        except StoreHostUnreachableError:
            await _refuse(scope, receive, send, 503, "model_store_host_unreachable")
            return
        if base_url is None:
            await self._app(scope, receive, send)
            return
        try:
            self._authorize(request)
        except HTTPException as error:
            await _refuse(scope, receive, send, error.status_code, error.detail)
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
        url = base_url.rstrip("/") + request.url.path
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
        try:
            upstream = await client.send(
                client.build_request(
                    request.method, url, content=body, headers=headers
                ),
                stream=True,
            )
        except httpx.HTTPError:
            await client.aclose()
            await _refuse(scope, receive, send, 503, "model_store_host_unreachable")
            return

        async def relay() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                await upstream.aclose()
                await client.aclose()

        response = StreamingResponse(
            relay(),
            status_code=upstream.status_code,
            headers={
                name: value
                for name, value in upstream.headers.items()
                if name.lower() in RESPONSE_HEADERS
            },
        )
        await response(scope, receive, send)


async def _refuse(
    scope: Scope, receive: Receive, send: Send, status: int, detail: object
) -> None:
    await JSONResponse({"detail": detail}, status_code=status)(scope, receive, send)
