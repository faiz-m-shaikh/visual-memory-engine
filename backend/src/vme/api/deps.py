"""Request-scoped access to the service container."""

import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, HTTPException, Request

from vme.services import Services


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


ServicesDep = Annotated[Services, Depends(get_services)]


@asynccontextmanager
async def received_file(request: Request, directory: Path, limit: int) -> AsyncIterator[Path]:
    """Save the request body to a temporary file, refusing anything over `limit`."""
    body = await request.body()
    if len(body) > limit:
        raise HTTPException(413, f"File exceeds the {limit // 1024**2} MB limit")
    with tempfile.NamedTemporaryFile(dir=directory, prefix="upload-", delete=False) as handle:
        path = Path(handle.name)
        try:
            handle.write(body)
            handle.flush()
            yield path
        finally:
            # Already gone when an import has taken ownership of it.
            path.unlink(missing_ok=True)
