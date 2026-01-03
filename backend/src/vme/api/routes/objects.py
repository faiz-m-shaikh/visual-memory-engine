from typing import Annotated

from fastapi import APIRouter, Query

from vme.api import schemas
from vme.api.convert import occurrence
from vme.api.deps import ServicesDep

router = APIRouter(prefix="/api/objects", tags=["objects"])


@router.get("")
def list_categories(services: ServicesDep) -> list[schemas.ObjectCategoryOut]:
    return [
        schemas.ObjectCategoryOut(
            label=category.label,
            media_count=category.media_count,
            occurrences=category.occurrences,
            best=occurrence(category.best),
        )
        for category in services.objects.categories()
    ]


@router.get("/{label}")
def list_occurrences(
    services: ServicesDep,
    label: str,
    min_confidence: Annotated[float, Query(ge=0, le=1)] = 0.0,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
) -> schemas.OccurrencePageOut:
    page = services.objects.occurrences(
        label, min_confidence=min_confidence, offset=offset, limit=limit
    )
    return schemas.OccurrencePageOut(
        items=[occurrence(item) for item in page.items],
        total=page.total,
        seen_with=[schemas.SeenWith(label=name, frames=count) for name, count in page.seen_with],
    )
