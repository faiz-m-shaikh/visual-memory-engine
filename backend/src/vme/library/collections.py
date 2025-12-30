"""User-made collections."""

from dataclasses import dataclass

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.exc import IntegrityError

from vme.db.models import Collection, CollectionItem, Media
from vme.db.session import Database
from vme.errors import ConflictError, NotFoundError

@dataclass(frozen=True, slots=True)
class CollectionSummary:
    id: int
    name: str
    item_count: int


class CollectionStore:
    def __init__(self, database: Database) -> None:
        self._database = database

    def summaries(self) -> list[CollectionSummary]:
        with self._database.read() as session:
            collections = session.execute(
                select(Collection, func.count(CollectionItem.media_id))
                .outerjoin(CollectionItem)
                .group_by(Collection.id)
                .order_by(func.lower(Collection.name))
            ).all()
        return [
            CollectionSummary(collection.id, collection.name, count)
            for collection, count in collections
        ]

    def create(self, name: str) -> int:
        try:
            with self._database.write() as session:
                collection = Collection(name=name)
                session.add(collection)
                session.flush()
                return collection.id
        except IntegrityError as error:
            raise ConflictError(f"A collection named '{name}' already exists") from error

    def rename(self, collection_id: int, name: str) -> None:
        try:
            with self._database.write() as session:
                collection = session.get(Collection, collection_id)
                if collection is None:
                    raise NotFoundError("That collection does not exist")
                collection.name = name
        except IntegrityError as error:
            raise ConflictError(f"A collection named '{name}' already exists") from error

    def delete(self, collection_id: int) -> None:
        with self._database.write() as session:
            session.execute(delete(Collection).where(Collection.id == collection_id))

    def add(self, collection_id: int, media_ids: list[int]) -> None:
        with self._database.write() as session:
            if session.get(Collection, collection_id) is None:
                raise NotFoundError("That collection does not exist")
            existing = session.scalars(select(Media.id).where(Media.id.in_(media_ids))).all()
            if existing:
                session.execute(
                    insert(CollectionItem).on_conflict_do_nothing(),
                    [{"collection_id": collection_id, "media_id": i} for i in existing],
                )

    def remove(self, collection_id: int, media_ids: list[int]) -> None:
        with self._database.write() as session:
            session.execute(
                delete(CollectionItem).where(
                    CollectionItem.collection_id == collection_id,
                    CollectionItem.media_id.in_(media_ids),
                )
            )
