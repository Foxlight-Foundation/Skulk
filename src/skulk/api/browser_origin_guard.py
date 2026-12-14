"""Refuse state-changing browser requests from untrusted origins.

The API listens on every interface so the dashboard can be browsed from the
LAN, and CORS restricts which origins may *read* responses. CORS does not stop
a browser from *sending* a request: a page on any website can submit a form or
a body-less POST to ``http://<lan-address>:52415`` without a preflight, and a
DNS-rebound page reaches every route as if same-origin. Either way the side
effect happens even though the page never sees the reply.

This guard closes that gap for every state-changing HTTP method. It applies
the same Origin rule as the operator-mutation guard
(:func:`skulk.shared.models.remote_code_approval.browser_origin_trusted`):
an absent Origin (CLI, SDK, peers, the native app), an operator-allowlisted
origin, a loopback origin from a loopback peer, a private-LAN or CGNAT IPv4
origin, or a hostname this node knows as its own. Requests the authenticated
operator gateway has already authorized are left to that gateway's scopes.
"""

from collections.abc import Callable
from collections.abc import Set as AbstractSet
from http import HTTPStatus
from typing import Final, final

from starlette.requests import HTTPConnection, Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from skulk.api.operator_gateway import OPERATOR_GATEWAY_AUTHORIZED_SCOPE_KEY
from skulk.api.types import ErrorInfo, ErrorResponse
from skulk.shared.models.remote_code_approval import browser_origin_trusted

SAFE_METHODS: Final[frozenset[str]] = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})
"""Methods browsers treat as side-effect free; the guard never inspects them."""

UNTRUSTED_ORIGIN_MESSAGE: Final[str] = (
    "Cross-origin requests that change state are refused from this browser "
    "origin. Open the dashboard by this node's LAN address or hostname, or add "
    "the exact origin to SKULK_CORS_ALLOWED_ORIGINS."
)
"""Actionable refusal text returned with HTTP 403."""


@final
class BrowserOriginGuard:
    """ASGI middleware refusing state-changing requests from untrusted origins.

    Args:
        app: The wrapped ASGI application.
        self_host_names: Returns the lowercased hostnames this node knows as
            its own. Called per request so names learned after startup (for
            example the Tailscale MagicDNS name) apply immediately.
        allowed_origins: Exact operator-allowlisted origins, without
            trailing slashes.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        self_host_names: Callable[[], AbstractSet[str]],
        allowed_origins: AbstractSet[str],
    ) -> None:
        self._app = app
        self._self_host_names = self_host_names
        self._allowed_origins = frozenset(allowed_origins)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self._admits(scope):
            await self._app(scope, receive, send)
            return
        error = ErrorResponse(
            error=ErrorInfo(
                message=UNTRUSTED_ORIGIN_MESSAGE,
                type=HTTPStatus.FORBIDDEN.phrase,
                code=int(HTTPStatus.FORBIDDEN),
            )
        )
        response = JSONResponse(
            error.model_dump(), status_code=int(HTTPStatus.FORBIDDEN)
        )
        await response(scope, receive, send)

    def _admits(self, scope: Scope) -> bool:
        connection = HTTPConnection(scope)
        if connection.scope.get(OPERATOR_GATEWAY_AUTHORIZED_SCOPE_KEY) is True:
            return True
        request_method = Request(scope).method.upper()
        if request_method in SAFE_METHODS:
            return True
        client = connection.client
        return browser_origin_trusted(
            client.host if client is not None else None,
            connection.headers.get("origin"),
            self_host_names=self._self_host_names(),
            allowed_origins=self._allowed_origins,
        )
