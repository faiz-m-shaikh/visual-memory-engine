"""Request-scoped access to the service container."""

import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from vme.services import Services


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


ServicesDep = Annotated[Services, Depends(get_services)]


@asynccontextmanager
async def received_file(request: Request, directory: Path, limit: int) -> AsyncIterator[Path]:
    """Stream the request body to a temporary file, enforcing `limit` as it arrives.

    Files are sent as raw bodies rather than multipart forms, so a large video is
    written to disk once instead of being spooled by a form parser and copied.
    """
    with tempfile.NamedTemporaryFile(dir=directory, prefix="upload-", delete=False) as handle:
        path = Path(handle.name)
        try:
            received = 0
            async for chunk in request.stream():
                received += len(chunk)
                if received > limit:
                    raise HTTPException(413, f"File exceeds the {limit // 1024**2} MB limit")
                await run_in_threadpool(handle.write, chunk)
            handle.flush()
            yield path
        finally:
            # Already gone when an import has taken ownership of it.
            path.unlink(missing_ok=True)
