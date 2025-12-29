"""Browsing and deleting media."""

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from sqlalchemy import ColumnElement, Select, delete, func, select
from sqlalchemy.orm import Session, selectinload

from vme.db.models import Embedding, Frame, IndexJob, Media, MediaKind, MediaSource
from vme.db.session import Database
from vme.errors import NotFoundError
from vme.indexing.manager import IndexManager
from vme.indexing.records import vector_ids
from vme.media.formats import format_for_mime
from vme.media.images import PREVIEW_SIDE, load_rgb, save_scaled
from vme.media.storage import MediaStorage, available_path
from vme.search.duplicates import group_near_duplicates
from vme.search.filters import SearchFilters, media_conditions

SortKey = Literal["captured", "imported", "name", "size"]

_SORT_COLUMNS = {
    "captured": Media.captured_at,
    "imported": Media.imported_at,
    "name": func.lower(Media.filename),
    "size": Media.size_bytes,
}


@dataclass(frozen=True, slots=True)
class MediaCard:
    """What a grid needs to draw one item."""

    media: Media
    job: IndexJob
    cover_frame_id: int | None


@dataclass(frozen=True, slots=True)
class MediaPage:
    items: list[MediaCard]
    total: int


@dataclass(frozen=True, slots=True)
class DuplicateGroups:
    # The same bytes at several paths; (media, number of files).
    exact: list[tuple[MediaCard, int]]
    # Different files that look nearly the same.
    near: list[list[MediaCard]]


class MediaLibrary:
    def __init__(
        self,
        database: Database,
        storage: MediaStorage,
        indexes: IndexManager,
        commit_lock: threading.RLock,
        on_change: Callable[[], None],
    ) -> None:
        self._database = database
        self._storage = storage
        self._indexes = indexes
        self._commit_lock = commit_lock
        self._on_change = on_change

    def page(
        self,
        filters: SearchFilters,
        *,
        name_contains: str | None = None,
        sort: SortKey = "captured",
        descending: bool = True,
        offset: int = 0,
        limit: int = 60,
    ) -> MediaPage:
        conditions = media_conditions(filters)
        if name_contains:
            conditions.append(Media.filename.icontains(name_contains, autoescape=True))
        column = _SORT_COLUMNS[sort]
        order = (column.desc(), Media.id.desc()) if descending else (column.asc(), Media.id.asc())
        with self._database.read() as session:
            total = session.scalar(select(func.count()).select_from(Media).where(*conditions)) or 0
            query = card_query(*conditions).order_by(*order).offset(offset).limit(limit)
            return MediaPage(_cards(session, query), total)

    def cards(self, media_ids: Sequence[int]) -> dict[int, MediaCard]:
        with self._database.read() as session:
            found = _cards(session, card_query(Media.id.in_(media_ids)))
        return {card.media.id: card for card in found}

    def detail(self, media_id: int) -> Media:
        with self._database.read() as session:
            media = session.scalar(
                select(Media)
                .where(Media.id == media_id)
                .options(
                    selectinload(Media.job),
                    selectinload(Media.sources),
                    selectinload(Media.frames).selectinload(Frame.detections),
                )
            )
        if media is None:
            raise NotFoundError("That item is not in the library")
        return media

    def embedded_detections(self, media_id: int) -> set[int]:
        """Detections with their own embedding, which similar-object search can start from."""
        with self._database.read() as session:
            query = select(Embedding.detection_id).where(
                Embedding.media_id == media_id, Embedding.detection_id.is_not(None)
            )
            return {i for i in session.scalars(query) if i is not None}

    def original_path(self, media_id: int) -> tuple[Path, str]:
        """Location and MIME type of the original file."""
        with self._database.read() as session:
            media = session.scalar(
                select(Media).where(Media.id == media_id).options(selectinload(Media.sources))
            )
        if media is None:
            raise NotFoundError("That item is not in the library")
        return available_path(media), media.mime_type

    def thumbnail_path(self, frame_id: int) -> Path:
        path = self._storage.thumbnail(frame_id)
        if not path.is_file():
            raise NotFoundError("No thumbnail exists for this frame")
        return path

    def frame_image(self, frame_id: int) -> tuple[Path, str]:
        """A large, browser-displayable image of a frame."""
        with self._database.read() as session:
            frame = session.scalar(
                select(Frame)
                .where(Frame.id == frame_id)
                .options(selectinload(Frame.media).selectinload(Media.sources))
            )
        if frame is None:
            raise NotFoundError("That frame is not in the library")
        if frame.media.kind is MediaKind.VIDEO:
            return self._storage.video_frame(frame_id), "image/jpeg"

        media = frame.media
        small = max(media.width, media.height) <= PREVIEW_SIDE
        if small and format_for_mime(media.mime_type).browser_native:
            return available_path(media), media.mime_type
        preview = self._storage.preview(frame_id)
        if not preview.is_file():
            save_scaled(load_rgb(available_path(media), PREVIEW_SIDE), preview, PREVIEW_SIDE, 88)
        return preview, "image/jpeg"

    def delete(self, media_ids: list[int]) -> int:
        """Remove items from the library.

        Uploaded copies are deleted. Files imported from a folder belong to the user
        and are left where they are.
        """
        with self._commit_lock:
            with self._database.write() as session:
                found = list(session.scalars(select(Media.id).where(Media.id.in_(media_ids))))
                frame_ids = list(session.scalars(select(Frame.id).where(Frame.media_id.in_(found))))
                copies = list(
                    session.scalars(
                        select(MediaSource.path).where(
                            MediaSource.media_id.in_(found), MediaSource.managed.is_(True)
                        )
                    )
                )
                vectors = vector_ids(session, Embedding.media_id.in_(found))
                session.execute(delete(Media).where(Media.id.in_(found)))
            for space, ids in vectors.items():
                self._indexes.remove(space, ids)
            self._storage.discard_frames(frame_ids)
            for path in copies:
                Path(path).unlink(missing_ok=True)
        if found:
            self._on_change()
        return len(found)

    def duplicates(self, max_distance: int) -> DuplicateGroups:
        with self._database.read() as session:
            copies = {
                media_id: count
                for media_id, count in session.execute(
                    select(MediaSource.media_id, func.count())
                    .group_by(MediaSource.media_id)
                    .having(func.count() > 1)
                )
            }
            hashes = session.execute(
                select(Frame.media_id, Frame.phash)
                .join(Media)
                .where(Media.kind == MediaKind.IMAGE)
                .order_by(Frame.media_id)
            ).all()
        groups = group_near_duplicates(
            ((media_id, phash) for media_id, phash in hashes if phash is not None), max_distance
        )
        cards = self.cards([*copies, *(media_id for group in groups for media_id in group)])
        return DuplicateGroups(
            exact=[(cards[i], n) for i, n in copies.items() if i in cards],
            near=[[cards[i] for i in group if i in cards] for group in groups],
        )


def card_query(*conditions: ColumnElement[bool]) -> Select[Media, IndexJob, int | None]:
    cover = (
        select(func.min(Frame.id))
        .where(Frame.media_id == Media.id)
        .correlate(Media)
        .scalar_subquery()
    )
    return select(Media, IndexJob, cover).join(IndexJob).where(*conditions)


def _cards(session: Session, query: Select[Media, IndexJob, int | None]) -> list[MediaCard]:
    return [MediaCard(media, job, cover) for media, job, cover in session.execute(query)]
