"""Keeps other websites from talking to the local server.

Binding to localhost is not enough on its own: any page open in the user's browser
can send requests there. Checking Host defeats DNS rebinding, and checking Origin
on requests that change something defeats cross-site request forgery.
"""

from collections.abc import Collection

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


class LocalOnlyMiddleware:
    def __init__(
        self, app: ASGIApp, allowed_hosts: Collection[str], allowed_origins: Collection[str]
    ) -> None:
        self._app = app
        self._hosts = frozenset(allowed_hosts)
        self._origins = frozenset(allowed_origins)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        host = headers.get("host", "")
        origin = headers.get("origin")
        if _hostname(host) not in self._hosts:
            await _reject("Unrecognized host")(scope, receive, send)
            return
        same_origin = origin == f"{scope['scheme']}://{host}"
        if (
            scope["method"] not in _SAFE_METHODS
            and origin is not None
            and not same_origin
            and origin not in self._origins
        ):
            await _reject("Cross-origin request refused")(scope, receive, send)
            return
        await self._app(scope, receive, send)


def _hostname(host: str) -> str:
    if host.startswith("["):
        return host.partition("]")[0] + "]"
    return host.partition(":")[0]


def _reject(detail: str) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=403)
