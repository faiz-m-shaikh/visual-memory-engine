from datetime import UTC, datetime
from pathlib import PurePath
from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from vme.api import schemas
from vme.api.convert import media_detail, media_summary
from vme.api.deps import ServicesDep, received_file
from vme.library.media import SortKey
from vme.search.filters import SearchFilters

router = APIRouter(prefix="/api", tags=["media"])

# Frame ids are never reused and their images never change, so they can be cached for good.
_IMMUTABLE = {"Cache-Control": "private, max-age=31536000, immutable"}


class MediaQuery(SearchFilters):
    name: str | None = None
    sort: SortKey = "captured"
    descending: bool = True
    offset: int = Query(0, ge=0)
    limit: int = Query(60, ge=1, le=200)


@router.get("/media")
def list_media(
    services: ServicesDep, query: Annotated[MediaQuery, Query()]
) -> schemas.MediaPageOut:
    filters = SearchFilters.model_validate(
        query.model_dump(include=set(SearchFilters.model_fields))
    )
    page = services.library.page(
        filters,
        name_contains=query.name,
        sort=query.sort,
        descending=query.descending,
        offset=query.offset,
        limit=query.limit,
    )
    return schemas.MediaPageOut(items=[media_summary(c) for c in page.items], total=page.total)


@router.post("/media", status_code=201)
async def upload_media(
    request: Request,
    services: ServicesDep,
    filename: Annotated[str, Query(min_length=1, max_length=512)],
    last_modified_ms: Annotated[int | None, Query(ge=0, le=4_102_444_800_000)] = None,
) -> schemas.ImportOut:
    """Import one file sent as the raw request body."""
    settings = services.settings
    # Only ever displayed; the stored file is named after its content hash.
    display_name = PurePath(filename.replace("\\", "/")).name or "untitled"
    modified = datetime.fromtimestamp(last_modified_ms / 1000, UTC) if last_modified_ms else None
    async with received_file(request, settings.paths.incoming, settings.max_upload_bytes) as path:
        result = await run_in_threadpool(
            services.importer.import_upload,
            path,
            display_name,
            modified,
        )
    return schemas.ImportOut(media_id=result.media_id, outcome=result.outcome.value)


@router.post("/media/delete")
def delete_media(services: ServicesDep, body: schemas.MediaIds) -> schemas.CountOut:
    return schemas.CountOut(count=services.library.delete(body.media_ids))


@router.get("/media/duplicates")
def list_duplicates(services: ServicesDep) -> schemas.DuplicatesOut:
    max_distance = services.preferences.get().duplicates.max_distance
    groups = services.library.duplicates(max_distance)
    return schemas.DuplicatesOut(
        exact=[
            schemas.DuplicateFile(media=media_summary(card), copies=copies)
            for card, copies in groups.exact
        ],
        near=[[media_summary(card) for card in group] for group in groups.near],
        max_distance=max_distance,
    )


@router.get("/media/{media_id}")
def get_media(services: ServicesDep, media_id: int) -> schemas.MediaDetail:
    media = services.library.detail(media_id)
    return media_detail(media, services.library.embedded_detections(media_id))


@router.get("/media/{media_id}/file")
def get_original(services: ServicesDep, media_id: int) -> FileResponse:
    path, mime_type = services.library.original_path(media_id)
    return FileResponse(path, media_type=mime_type, headers=_IMMUTABLE)


@router.get("/frames/{frame_id}/thumbnail")
def get_thumbnail(services: ServicesDep, frame_id: int) -> FileResponse:
    path = services.library.thumbnail_path(frame_id)
    return FileResponse(path, media_type="image/webp", headers=_IMMUTABLE)


@router.get("/frames/{frame_id}/image")
def get_frame_image(services: ServicesDep, frame_id: int) -> FileResponse:
    path, mime_type = services.library.frame_image(frame_id)
    return FileResponse(path, media_type=mime_type, headers=_IMMUTABLE)
