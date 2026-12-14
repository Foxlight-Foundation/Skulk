"""Authentication boundary for the relay-only canonical Skulk API listener."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, cast, final

from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from skulk.api.mobile_compat import MOBILE_COMPAT_PATHS, sanitize_mobile_gateway_json
from skulk.operator.pairing import (
    OperatorCredentialExpiredError,
    OperatorCredentialInvalidError,
    OperatorPairingService,
    OperatorScope,
    OperatorScopeError,
    PairingGatewayNotInitializedError,
)
from skulk.operator.plugin_scopes import required_plugin_scope

_UNAUTHENTICATED_PATHS: Final = frozenset(
    {
        "/v1/auth/pairing-sessions/challenge",
        "/v1/auth/pairing-sessions/exchange",
        "/v1/auth/token",
    }
)
_DIRECT_DASHBOARD_ONLY_PREFIXES: Final = (
    "/v1/auth/pairing-capacity",
    "/v1/auth/pairing-invitations",
    "/v1/auth/plugin-grants",
    "/v1/auth/remote-pairing",
)
_MODEL_PREFIXES: Final = ("/v1/models", "/models", "/model-store", "/v1/store")
_INFERENCE_PREFIXES: Final = (
    "/v1/chat",
    "/v1/responses",
    "/v1/embeddings",
    "/v1/audio",
    "/v1/images",
    "/v1/realtime",
    "/v1/fabric/chains",
    "/bench/",
)
OPERATOR_GATEWAY_AUTHORIZED_SCOPE_KEY: Final = "skulk.operator_gateway_authorized"
"""ASGI scope marker set only after operator bearer validation succeeds."""
_MAX_MOBILE_COMPAT_BODY_BYTES: Final = 16 * 1024 * 1024


@final
class OperatorGatewayAuthorization:
    """Require scoped operator credentials on the relay-only ASGI listener.

    The wrapper serves the existing FastAPI application without adding an
    operator-specific model, inference, or command surface. Pairing challenge,
    exchange, and refresh remain reachable before access-token validation.
    """

    def __init__(self, app: ASGIApp, service: OperatorPairingService) -> None:
        """Wrap the canonical application with one pairing service."""

        self._app = app
        self._service = service

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Validate the request before invoking the canonical application."""

        scope_type = cast(str, scope["type"])
        if scope_type not in {"http", "websocket"}:
            await self._app(scope, receive, send)
            return
        path = cast(str, scope.get("path", ""))
        if path.startswith(_DIRECT_DASHBOARD_ONLY_PREFIXES):
            await _deny(
                scope,
                receive,
                send,
                status_code=404,
                detail="route unavailable",
            )
            return
        if path in _UNAUTHENTICATED_PATHS:
            await self._app(scope, receive, send)
            return
        required_scopes = _required_scopes(scope)
        try:
            bearer = _bearer_from_scope(scope)
            self._service.validate_access_token(
                bearer,
                required_scopes=required_scopes,
            )
        except PairingGatewayNotInitializedError:
            await _deny(
                scope,
                receive,
                send,
                status_code=503,
                detail="operator gateway unavailable",
            )
            return
        except OperatorScopeError:
            await _deny(
                scope, receive, send, status_code=403, detail="operator scope denied"
            )
            return
        except (OperatorCredentialInvalidError, OperatorCredentialExpiredError):
            await _deny(
                scope,
                receive,
                send,
                status_code=401,
                detail="operator credential invalid",
            )
            return
        scope[OPERATOR_GATEWAY_AUTHORIZED_SCOPE_KEY] = True
        method = cast(str, scope.get("method", "GET")).upper()
        if scope_type == "http" and method == "GET" and path in MOBILE_COMPAT_PATHS:
            await self._serve_mobile_compat(scope, receive, send, path=path)
            return
        await self._app(scope, receive, send)

    async def _serve_mobile_compat(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        *,
        path: str,
    ) -> None:
        """Buffer and sanitize one bounded JSON read response for released mobile apps."""
        start_message: Message | None = None
        passthrough = False
        body = bytearray()

        async def intercept_send(message: Message) -> None:
            nonlocal start_message, passthrough
            msg_type = cast(str, message["type"])
            if msg_type == "http.response.start":
                status_code = cast(int, message.get("status", 0))
                headers = cast(
                    Sequence[tuple[bytes, bytes]],
                    message.get("headers", ()),
                )
                if status_code == 200 and _is_json_content_type(headers):
                    start_message = message
                    return
                passthrough = True
                await send(message)
                return

            if passthrough or start_message is None or msg_type != "http.response.body":
                await send(message)
                return

            chunk = cast(bytes, message.get("body", b""))
            more_body = bool(cast(object, message.get("more_body", False)))
            if len(body) + len(chunk) > _MAX_MOBILE_COMPAT_BODY_BYTES:
                # Exceeded buffering bound: flush buffered bytes unmodified.
                passthrough = True
                await send(start_message)
                start_message = None
                if body:
                    await send(
                        {
                            "type": "http.response.body",
                            "body": bytes(body),
                            "more_body": True,
                        }
                    )
                    body.clear()
                await send(message)
                return

            body.extend(chunk)
            if more_body:
                return

            sanitized = sanitize_mobile_gateway_json(path, bytes(body))
            raw_headers = cast(
                Sequence[tuple[bytes, bytes]],
                start_message.get("headers", ()),
            )
            updated_headers = [
                (name, value)
                for name, value in raw_headers
                if name.lower() != b"content-length"
            ]
            updated_headers.append(
                (b"content-length", str(len(sanitized)).encode("ascii"))
            )
            updated_start: Message = {
                **start_message,
                "headers": updated_headers,
            }
            start_message = None
            await send(updated_start)
            await send(
                {
                    "type": "http.response.body",
                    "body": sanitized,
                    "more_body": False,
                }
            )

        await self._app(scope, receive, intercept_send)
        if start_message is not None:
            await send(start_message)


def _is_json_content_type(headers: Sequence[tuple[bytes, bytes]]) -> bool:
    """Return whether raw ASGI response headers declare JSON content."""
    for name, value in headers:
        if name.lower() == b"content-type":
            media_type = value.split(b";", 1)[0].strip().lower()
            return media_type == b"application/json"
    return False


def _required_scopes(scope: Scope) -> Sequence[OperatorScope]:
    """Map canonical routes onto the smallest existing operator scope."""

    path = cast(str, scope.get("path", ""))
    plugin_scope = required_plugin_scope(cast(str, scope.get("method", "GET")), path)
    if plugin_scope is not None:
        return (plugin_scope,)
    if path.startswith("/v1/auth/devices"):
        return ("devices:manage",)
    if path == "/v1/music/edits" or path.startswith((*_INFERENCE_PREFIXES, "/v1/music/edits/")):
        return ("chat:write",)
    if path.startswith(_MODEL_PREFIXES):
        method = cast(str, scope.get("method", "GET")).upper()
        return (
            ("models:read",)
            if method in {"GET", "HEAD", "OPTIONS"}
            else ("operations:write",)
        )
    method = cast(str, scope.get("method", "GET")).upper()
    if scope["type"] == "http" and method in {"GET", "HEAD", "OPTIONS"}:
        return ("cluster:read",)
    return ("operations:write",)


def _bearer_from_scope(scope: Scope) -> str:
    """Extract one exact bearer from raw ASGI headers."""

    raw_authorization: bytes | None = None
    headers = cast(Sequence[tuple[bytes, bytes]], scope.get("headers", ()))
    for name, value in headers:
        if name.lower() == b"authorization":
            if raw_authorization is not None:
                raise OperatorCredentialInvalidError(
                    "multiple authorization headers are invalid"
                )
            raw_authorization = value
    if raw_authorization is None:
        raise OperatorCredentialInvalidError("operator bearer is required")
    try:
        authorization = raw_authorization.decode("ascii")
    except UnicodeDecodeError as exc:
        raise OperatorCredentialInvalidError("operator bearer is invalid") from exc
    scheme, separator, token = authorization.partition(" ")
    if separator != " " or scheme.lower() != "bearer" or not token.strip():
        raise OperatorCredentialInvalidError("operator bearer is invalid")
    return token.strip()


async def _deny(
    scope: Scope,
    receive: Receive,
    send: Send,
    *,
    status_code: int,
    detail: str,
) -> None:
    """Return a payload-safe denial for HTTP or WebSocket requests."""

    if scope["type"] == "websocket":
        message: Message = {
            "type": "websocket.close",
            "code": 1008,
            "reason": detail,
        }
        await send(message)
        return
    response = JSONResponse(
        {"detail": detail},
        status_code=status_code,
        headers={"WWW-Authenticate": "Bearer"} if status_code == 401 else None,
    )
    await response(scope, receive, send)
