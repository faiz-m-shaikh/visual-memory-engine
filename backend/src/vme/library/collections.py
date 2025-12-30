"""User-made collections."""

from collections import defaultdict
from dataclasses import dataclass

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.exc import IntegrityError

from vme.db.models import Collection, CollectionItem, Frame, Media
from vme.db.session import Database
from vme.errors import ConflictError, NotFoundError

_COVERS = 4


@dataclass(frozen=True, slots=True)
class CollectionSummary:
    id: int
    name: str
    item_count: int
    cover_frame_ids: list[int]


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
            position = func.row_number().over(
                partition_by=CollectionItem.collection_id,
                order_by=(CollectionItem.added_at.desc(), CollectionItem.media_id.desc()),
            )
            newest = select(
                CollectionItem.collection_id, CollectionItem.media_id, position.label("position")
            ).subquery()
            covers: dict[int, list[int]] = defaultdict(list)
            for collection_id, frame_id in session.execute(
                select(newest.c.collection_id, func.min(Frame.id))
                .join(Frame, Frame.media_id == newest.c.media_id)
                .where(newest.c.position <= _COVERS)
                .group_by(newest.c.collection_id, newest.c.media_id)
                .order_by(newest.c.position)
            ):
                covers[collection_id].append(frame_id)
        return [
            CollectionSummary(collection.id, collection.name, count, covers[collection.id])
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
