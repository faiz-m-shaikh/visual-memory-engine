from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from vme.api import schemas
from vme.api.convert import search_out
from vme.api.deps import ServicesDep, received_file
from vme.db.models import MediaKind
from vme.errors import InvalidMediaError
from vme.media.formats import identify
from vme.media.images import load_rgb
from vme.search.filters import SearchFilters
from vme.search.results import ImageScope

router = APIRouter(prefix="/api", tags=["search"])

_MAX_QUERY_IMAGE_BYTES = 64 * 1024**2
Limit = Annotated[int, Query(ge=1, le=300)]


@router.post("/search/text")
def search_text(services: ServicesDep, body: schemas.TextSearchIn) -> schemas.SearchOut:
    outcome = services.search.by_text(body.query, body.filters, body.limit)
    return search_out(outcome, services.library)


@router.post("/search/image")
async def search_image(
    request: Request,
    services: ServicesDep,
    scope: ImageScope = ImageScope.SCENE,
    filters: Annotated[str, Query(max_length=4000)] = "{}",
    limit: Limit = 48,
) -> schemas.SearchOut:
    """Search by an example image sent as the raw request body. The image is not kept."""
    try:
        parsed = SearchFilters.model_validate_json(filters)
    except ValidationError as error:
        raise HTTPException(422, "Invalid filters") from error

    async with received_file(
        request, services.settings.paths.incoming, _MAX_QUERY_IMAGE_BYTES
    ) as path:

        def run() -> schemas.SearchOut:
            if identify(path).kind is not MediaKind.IMAGE:
                raise InvalidMediaError("Search with an image, not a video")
            outcome = services.search.by_image(load_rgb(path), scope, parsed, limit)
            return search_out(outcome, services.library)

        return await run_in_threadpool(run)


@router.get("/media/{media_id}/similar")
def similar_media(services: ServicesDep, media_id: int, limit: Limit = 12) -> schemas.SearchOut:
    return search_out(services.search.similar_to_media(media_id, limit), services.library)


@router.get("/detections/{detection_id}/similar")
def similar_objects(
    services: ServicesDep, detection_id: int, limit: Limit = 48
) -> schemas.SearchOut:
    return search_out(services.search.similar_to_region(detection_id, limit), services.library)
