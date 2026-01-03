"""FastAPI application factory."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

import vme
from vme.api.routes import collections, indexing, media, memory, objects, search, system
from vme.api.security import LocalOnlyMiddleware
from vme.config import Settings
from vme.errors import (
    ConflictError,
    InferenceError,
    InvalidMediaError,
    ModelsUnavailableError,
    NotFoundError,
    PathNotAllowedError,
    VMEError,
)
from vme.services import Services
from vme.vision.types import VisionBackend

logger = logging.getLogger(__name__)

_STATUS_CODES: dict[type[VMEError], int] = {
    NotFoundError: 404,
    ConflictError: 409,
    InvalidMediaError: 422,
    PathNotAllowedError: 422,
    ModelsUnavailableError: 503,
    InferenceError: 500,
}
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]")


def create_app(settings: Settings, vision: VisionBackend | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        services = Services(settings, vision)
        app.state.services = services
        await run_in_threadpool(services.start)
        logger.info("Ready", extra={"data_dir": str(settings.data_dir)})
        yield
        await run_in_threadpool(services.close)

    app = FastAPI(title="Visual Memory Engine", version=vme.__version__, lifespan=lifespan)
    app.add_middleware(
        LocalOnlyMiddleware,
        allowed_hosts={*_LOCAL_HOSTS, settings.host},
        allowed_origins=settings.dev_origins,
    )
    app.add_exception_handler(VMEError, _handle_domain_error)
    for module in (media, search, objects, memory, collections, indexing, system):
        app.include_router(module.router)
    if settings.frontend_dist and (settings.frontend_dist / "index.html").is_file():
        _serve_frontend(app, settings.frontend_dist)
    return app


async def _handle_domain_error(_request: Request, error: Exception) -> Response:
    status = _STATUS_CODES.get(type(error), 500)  # type: ignore[arg-type]
    return JSONResponse({"detail": str(error)}, status_code=status)


def _serve_frontend(app: FastAPI, dist: Path) -> None:
    app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> Response:
        if path.startswith("api/"):
            return JSONResponse({"detail": "Not found"}, status_code=404)
        # Client-side routes all load the same document.
        return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})
