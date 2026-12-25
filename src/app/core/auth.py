import hmac
from collections.abc import Awaitable, Callable, Iterable, MutableMapping
from typing import Any
from urllib.parse import parse_qs

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.core.settings import get_settings

PUBLIC_PATHS = frozenset({"/health"})
BEARER_PREFIX = "bearer "

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


def _bearer_from_headers(headers: Iterable[tuple[bytes, bytes]]) -> str | None:
    for raw_name, raw_value in headers:
        if raw_name.lower() == b"authorization":
            value = raw_value.decode("latin-1").strip()
            if value.lower().startswith(BEARER_PREFIX):
                token = value[len(BEARER_PREFIX) :].strip()
                return token or None
            return None
    return None


def _token_from_query(query_string: bytes) -> str | None:
    if not query_string:
        return None
    values = parse_qs(query_string.decode("latin-1")).get("token")
    if not values:
        return None
    token = values[0].strip()
    return token or None


class BearerAuthMiddleware:
    """Timing-safe Bearer authentication for HTTP and WebSocket routes.

    Protects every route except `/health` and CORS `OPTIONS` preflights. In `production` or
    `live` trading mode (when `fail_closed_provider` returns True), missing `API_AUTH_TOKEN`
    fails closed with HTTP 503 / WebSocket close 1011 instead of allowing unauthenticated access.
    WebSocket query-string tokens (`?token=`) are disabled by default to avoid URL secret leakage.
    """

    def __init__(
        self,
        app: ASGIApp,
        token_provider: Callable[[], str | None],
        *,
        fail_closed_provider: Callable[[], bool] | None = None,
        allow_query_token_provider: Callable[[], bool] | None = None,
    ) -> None:
        self.app = app
        self.token_provider = token_provider
        self.fail_closed_provider = fail_closed_provider or (lambda: False)
        self.allow_query_token_provider = allow_query_token_provider or (lambda: False)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = scope.get("type")
        if kind == "http":
            method = str(scope.get("method", "")).upper()
            path = str(scope.get("path", ""))
            if method == "OPTIONS" or path in PUBLIC_PATHS:
                await self.app(scope, receive, send)
                return

        expected = self.token_provider()
        if not expected:
            if self.fail_closed_provider():
                if kind == "http":
                    response = JSONResponse(
                        {"detail": "Authentication is not configured"},
                        status_code=503,
                    )
                    await response(scope, receive, send)
                    return
                if kind == "websocket":
                    await send({"type": "websocket.close", "code": 1011})
                    return
            await self.app(scope, receive, send)
            return

        if kind == "http":
            provided = _bearer_from_headers(scope.get("headers", ()))
            if provided is None or not hmac.compare_digest(provided, expected):
                response = JSONResponse(
                    {"detail": "Unauthorized"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
                await response(scope, receive, send)
                return
            await self.app(scope, receive, send)
            return

        if kind == "websocket":
            provided = _bearer_from_headers(scope.get("headers", ()))
            if provided is None and self.allow_query_token_provider():
                provided = _token_from_query(bytes(scope.get("query_string", b"")))
            if provided is None or not hmac.compare_digest(provided, expected):
                await send({"type": "websocket.close", "code": 4401})
                return
            await self.app(scope, receive, send)
            return

        await self.app(scope, receive, send)


def install_bearer_auth(
    app: FastAPI,
    token_provider: Callable[[], str | None] | None = None,
    *,
    fail_closed_provider: Callable[[], bool] | None = None,
    allow_query_token_provider: Callable[[], bool] | None = None,
) -> None:
    """Attach Bearer token enforcement (fails closed in production or live trading mode)."""
    provider = token_provider or (lambda: get_settings().api_auth_token)
    fail_closed = fail_closed_provider or (
        lambda: (
            get_settings().environment == "production"
            or get_settings().alpaca_trading_mode == "live"
        )
    )
    allow_query = allow_query_token_provider or (lambda: get_settings().allow_ws_query_token)
    app.add_middleware(
        BearerAuthMiddleware,
        token_provider=provider,
        fail_closed_provider=fail_closed,
        allow_query_token_provider=allow_query,
    )
