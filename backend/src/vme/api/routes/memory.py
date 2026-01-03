from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, Request
from starlette.concurrency import run_in_threadpool

from vme.api import schemas
from vme.api.convert import media_items, remembered
from vme.api.deps import ServicesDep

router = APIRouter(prefix="/api", tags=["memory"])

SessionKey = Annotated[str, Path(pattern=r"^[\w-]{8,64}$")]

_MAX_PICTURE_BYTES = 4 * 1024**2


@router.get("/find")
def find(
    services: ServicesDep, q: Annotated[str, Query(min_length=1, max_length=300)]
) -> schemas.AnswerOut:
    answer = services.memory.find(q)
    return schemas.AnswerOut(
        certain=answer.certain, things=[remembered(entry) for entry in answer.things]
    )


@router.get("/things")
def list_things(services: ServicesDep) -> list[schemas.ThingOut]:
    return [remembered(entry) for entry in services.memory.things()]


@router.get("/things/{thing_id}")
def get_thing(services: ServicesDep, thing_id: int) -> schemas.ThingOut:
    return remembered(services.memory.thing(thing_id))


@router.delete("/things/{thing_id}", status_code=204)
def forget_thing(services: ServicesDep, thing_id: int) -> None:
    services.memory.forget(thing_id)


@router.get("/sightings/{item_id}/evidence")
def get_evidence(services: ServicesDep, item_id: int) -> schemas.EvidenceOut:
    return schemas.EvidenceOut.model_validate(services.memory.evidence(item_id))


@router.get("/media/{media_id}/items")
def list_media_items(services: ServicesDep, media_id: int) -> list[schemas.TrackedItemOut]:
    memory = services.memory
    return media_items(memory.items_of(media_id), memory.recordings_per_thing())


@router.post("/live/{key}")
async def show_live_picture(
    request: Request, services: ServicesDep, key: SessionKey
) -> list[schemas.LiveObjectOut]:
    """Send one camera picture as a JPEG and get back what is in it right now."""
    picture = bytearray()
    async for chunk in request.stream():
        picture += chunk
        if len(picture) > _MAX_PICTURE_BYTES:
            raise HTTPException(413, "The camera picture is too large")

    def look() -> list[schemas.LiveObjectOut]:
        session = services.live.get(key)
        return [
            schemas.LiveObjectOut(
                id=o.id,
                name=o.known.name if o.known else o.label,
                certainty=o.certainty,
                box=schemas.Box(x1=o.box[0], y1=o.box[1], x2=o.box[2], y2=o.box[3]),
                known=remembered(o.known) if o.known else None,
            )
            for o in session.show(bytes(picture))
        ]

    return await run_in_threadpool(look)


@router.delete("/live/{key}", status_code=204)
def end_live(services: ServicesDep, key: SessionKey) -> None:
    services.live.end(key)
