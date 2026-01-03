from fastapi import APIRouter

from vme.api import schemas
from vme.api.deps import ServicesDep

router = APIRouter(prefix="/api/collections", tags=["collections"])


@router.get("")
def list_collections(services: ServicesDep) -> list[schemas.CollectionOut]:
    return [schemas.CollectionOut.model_validate(c) for c in services.collections.summaries()]


@router.post("", status_code=201)
def create_collection(services: ServicesDep, body: schemas.CollectionName) -> schemas.CollectionOut:
    collection_id = services.collections.create(body.name)
    return schemas.CollectionOut(id=collection_id, name=body.name, item_count=0, cover_frame_ids=[])


@router.patch("/{collection_id}", status_code=204)
def rename_collection(
    services: ServicesDep, collection_id: int, body: schemas.CollectionName
) -> None:
    services.collections.rename(collection_id, body.name)


@router.delete("/{collection_id}", status_code=204)
def delete_collection(services: ServicesDep, collection_id: int) -> None:
    services.collections.delete(collection_id)
    services.search.invalidate()


@router.post("/{collection_id}/items", status_code=204)
def add_items(services: ServicesDep, collection_id: int, body: schemas.MediaIds) -> None:
    services.collections.add(collection_id, body.media_ids)
    services.search.invalidate()


@router.post("/{collection_id}/items/remove", status_code=204)
def remove_items(services: ServicesDep, collection_id: int, body: schemas.MediaIds) -> None:
    services.collections.remove(collection_id, body.media_ids)
    services.search.invalidate()
