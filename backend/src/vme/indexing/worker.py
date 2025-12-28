"""The indexing pipeline: a single background thread working through a durable queue.

Each item goes through two stages. `prepare` decodes the file, extracts frames and
writes thumbnails; it needs no models, so new media is browsable straight away and
imports work before the weights are downloaded. `analyze` runs the models. Job state
lives in SQLite, so a restart resumes where the previous run stopped.
"""

import itertools
import logging
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session, selectinload

from vme.config import Preferences
from vme.db.models import Embedding, Frame, IndexJob, JobStatus, Media, MediaKind, utcnow
from vme.db.session import Database
from vme.errors import InferenceError, InvalidMediaError, ModelsUnavailableError, VMEError
from vme.indexing.analysis import BatchAnalysis, FrameTask, analyze_frames
from vme.indexing.items import store_items
from vme.indexing.manager import IndexManager
from vme.indexing.records import store_batch, vector_ids
from vme.indexing.tracking import Sighting, Track, follow_objects, objects_in_still
from vme.media import video
from vme.media.hashing import perceptual_hash
from vme.media.images import (
    ANALYSIS_SIDE,
    THUMBNAIL_SIDE,
    RgbArray,
    load_rgb,
    save_scaled,
    sharpness,
)
from vme.media.storage import MediaStorage, available_path
from vme.vision.naming import Namer
from vme.vision.types import VisionBackend

logger = logging.getLogger(__name__)

_BATCH = 16
# Smaller, so that progress moves visibly while a video is analyzed.
_VIDEO_BATCH = 4
_DECODE_THREADS = 4
_IDLE_POLL_S = 5.0
_FLUSH_INTERVAL_S = 30.0


class _ModelsChanged(Exception):
    """The active models were switched while a batch was being analyzed."""


class IndexingWorker:
    def __init__(
        self,
        database: Database,
        storage: MediaStorage,
        vision: VisionBackend,
        indexes: IndexManager,
        preferences: Callable[[], Preferences],
        on_change: Callable[[], None] = lambda: None,
        remember: Callable[[Session, int], None] = lambda _session, _media_id: None,
    ) -> None:
        self._database = database
        self._storage = storage
        self._vision = vision
        self._namer = Namer(vision)
        self._indexes = indexes
        self._preferences = preferences
        self._on_change = on_change
        self._remember = remember
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._thread: threading.Thread | None = None
        self._blocked_reason: str | None = None
        # Held while results are committed to both SQLite and the vector indexes.
        # Deleting media and switching models take it too, so they never see one
        # updated without the other. It is not held during decoding or inference.
        self.commit_lock = threading.RLock()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    @property
    def blocked_reason(self) -> str | None:
        """Why analysis cannot run at all, as opposed to one item failing."""
        return self._blocked_reason

    def start(self) -> None:
        self.recover()
        self._thread = threading.Thread(target=self._run, name="indexing-worker", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=30)

    def notify(self) -> None:
        self._wake.set()

    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()
        self.notify()

    def recover(self) -> None:
        """Requeue items that were in flight when the process last stopped."""
        with self._database.write() as session:
            for interrupted, restart_from in (
                (JobStatus.PREPARING, JobStatus.PENDING),
                (JobStatus.ANALYZING, JobStatus.PREPARED),
            ):
                session.execute(
                    update(IndexJob)
                    .where(IndexJob.status == interrupted)
                    .values(status=restart_from, frames_done=0)
                )

    def retry(self, media_ids: list[int] | None = None) -> int:
        """Requeue failed items: all of them, or only those given."""
        query = update(IndexJob).where(IndexJob.status == JobStatus.FAILED)
        if media_ids is not None:
            query = query.where(IndexJob.media_id.in_(media_ids))
        query = query.values(
            status=JobStatus.PENDING, error=None, frames_done=0, queued_at=utcnow()
        )
        with self._database.write() as session:
            requeued = session.scalars(query.returning(IndexJob.media_id)).all()
        self.notify()
        return len(requeued)

    def reanalyze_all(self, resample_videos: bool = False) -> None:
        """Queue every prepared item again, e.g. after switching models or thresholds."""
        done = IndexJob.status.in_([JobStatus.INDEXED, JobStatus.ANALYZING])
        videos = select(Media.id).where(Media.kind == MediaKind.VIDEO)
        with self._database.write() as session:
            if resample_videos:
                session.execute(
                    update(IndexJob)
                    .where(done, IndexJob.media_id.in_(videos))
                    .values(status=JobStatus.PENDING, frames_done=0, queued_at=utcnow())
                )
            session.execute(
                update(IndexJob)
                .where(done)
                .values(status=JobStatus.PREPARED, frames_done=0, queued_at=utcnow())
            )
        self.notify()

    def run_until_idle(self) -> None:
        """Process everything that can be processed, on the calling thread."""
        while self.step():
            pass
        self._indexes.flush()

    def step(self) -> bool:
        """Do one batch of work. Returns False when there is nothing to do."""
        if ids := self._claim(JobStatus.PENDING, JobStatus.PREPARING, _BATCH):
            self._prepare_batch(ids)
            return True
        if not self._vision.is_ready():
            return False
        try:
            worked = self._analyze_next()
        except ModelsUnavailableError as error:
            # Items stay queued: a runtime that cannot start says nothing about them.
            logger.error("Analysis is blocked", extra={"error": str(error)})
            self._blocked_reason = str(error)
            return False
        self._blocked_reason = None
        return worked

    def _analyze_next(self) -> bool:
        if ids := self._claim(JobStatus.PREPARED, JobStatus.ANALYZING, _BATCH, MediaKind.IMAGE):
            self._analyze_images(ids)
            return True
        if ids := self._claim(JobStatus.PREPARED, JobStatus.ANALYZING, 1, MediaKind.VIDEO):
            self._guarded(ids[0], self._analyze_video, ids[0])
            return True
        return False

    def _run(self) -> None:
        last_flush = time.monotonic()
        while not self._stop.is_set():
            try:
                worked = not self.paused and self.step()
                if not worked or time.monotonic() - last_flush > _FLUSH_INTERVAL_S:
                    self._indexes.flush()
                    last_flush = time.monotonic()
            except Exception:
                logger.exception("Indexing step failed")
                worked = False
            if not worked:
                self._wake.wait(_IDLE_POLL_S)
                self._wake.clear()

    def _claim(
        self, status: JobStatus, claimed: JobStatus, limit: int, kind: MediaKind | None = None
    ) -> list[int]:
        query = (
            select(IndexJob.media_id)
            .where(IndexJob.status == status)
            .order_by(IndexJob.queued_at, IndexJob.media_id)
            .limit(limit)
        )
        if kind is not None:
            query = query.join(Media).where(Media.kind == kind)
        with self._database.read() as session:
            if session.scalar(query.limit(1)) is None:
                return []
        with self._database.write() as session:
            ids = list(session.scalars(query))
            values: dict[str, object] = {
                "status": claimed,
                "started_at": utcnow(),
                "frames_done": 0,
            }
            if claimed is JobStatus.PREPARING:
                values["attempts"] = IndexJob.attempts + 1
            session.execute(update(IndexJob).where(IndexJob.media_id.in_(ids)).values(**values))
        return ids

    def _prepare_batch(self, media_ids: list[int]) -> None:
        with self._database.read() as session:
            items = session.scalars(
                select(Media).where(Media.id.in_(media_ids)).options(selectinload(Media.sources))
            ).all()
        stills = [media for media in items if media.kind is MediaKind.IMAGE]
        for media, image, decode_ms in self._decode(stills):
            self._guarded(media.id, self._prepare_still, media, image, decode_ms)
        for media in items:
            if media.kind is MediaKind.VIDEO:
                self._guarded(media.id, self._prepare_video, media)

    def _prepare_still(self, media: Media, image: RgbArray, decode_ms: float) -> None:
        started = time.perf_counter()
        self._discard_frames(media.id)
        self._add_frame(media.id, 0, image)
        self._mark_prepared(media.id, 1, decode_ms + _ms_since(started))

    def _prepare_video(self, media: Media) -> None:
        started = time.perf_counter()
        self._discard_frames(media.id)
        settings = self._preferences().video
        interval = video.sampling_interval_ms(
            media.duration_ms or 0, settings.sample_interval_s, settings.max_frames
        )
        count = 0
        for sample in video.sample_frames(
            available_path(media), interval, settings.max_frames, settings.skip_static_frames
        ):
            if self._stop.is_set():
                return  # Still marked as preparing, so the next start requeues it.
            self._add_frame(media.id, sample.timestamp_ms, sample.rgb, keep_frame=True)
            count += 1
        if not count:
            raise InvalidMediaError("No frames could be read from this video")
        self._mark_prepared(media.id, count, _ms_since(started))

    def _add_frame(
        self, media_id: int, timestamp_ms: int, image: RgbArray, keep_frame: bool = False
    ) -> None:
        phash = perceptual_hash(image)
        # Row and files go together, so a concurrent delete cannot leave files behind.
        with self.commit_lock:
            with self._database.write() as session:
                frame = Frame(media_id=media_id, timestamp_ms=timestamp_ms, phash=phash)
                session.add(frame)
                session.flush()
                frame_id = frame.id
            save_scaled(image, self._storage.thumbnail(frame_id), THUMBNAIL_SIDE)
            if keep_frame:
                path = self._storage.video_frame(frame_id)
                save_scaled(image, path, ANALYSIS_SIDE, quality=88)

    def _discard_frames(self, media_id: int) -> None:
        """Clear leftovers from an earlier attempt so that preparing is repeatable."""
        with self.commit_lock:
            with self._database.write() as session:
                frame_ids = list(
                    session.scalars(select(Frame.id).where(Frame.media_id == media_id))
                )
                vectors = vector_ids(session, Embedding.media_id == media_id)
                session.execute(delete(Frame).where(Frame.media_id == media_id))
            for space, ids in vectors.items():
                self._indexes.remove(space, ids)
            self._storage.discard_frames(frame_ids)

    def _mark_prepared(self, media_id: int, frames: int, elapsed_ms: float) -> None:
        with self._database.write() as session:
            session.execute(
                update(IndexJob)
                .where(IndexJob.media_id == media_id)
                .values(
                    status=JobStatus.PREPARED,
                    frames_total=frames,
                    frames_done=0,
                    timings_ms={"prepare": round(elapsed_ms, 1)},
                )
            )
        self._on_change()

    def _analyze_images(self, media_ids: list[int]) -> None:
        with self._database.read() as session:
            items = session.scalars(
                select(Media)
                .where(Media.id.in_(media_ids))
                .options(selectinload(Media.sources), selectinload(Media.frames))
            ).all()
        decoded = self._decode(items)
        for media, image, _ in decoded:
            if media.remembered:
                self._guarded(media.id, self._analyze_remembered_still, media, image)
        tasks = [
            FrameTask(media.frames[0].id, media.id, image)
            for media, image, _ in decoded
            if not media.remembered
        ]
        if not tasks:
            return
        try:
            self._analyze(tasks)
        except InferenceError as error:
            # One bad input should not fail its whole batch: retry each on its own.
            logger.warning("Batch failed, retrying individually", extra={"error": str(error)})
            for task in tasks:
                self._guarded(task.media_id, self._analyze, [task])
        except ModelsUnavailableError:
            self._release([task.media_id for task in tasks])
            raise
        except _ModelsChanged:
            self._release([task.media_id for task in tasks])
        except Exception as error:
            for task in tasks:
                self._fail(task.media_id, error)

    def _analyze_remembered_still(self, media: Media, image: RgbArray) -> None:
        task = FrameTask(media.frames[0].id, media.id, image)
        batch, ids = self._analyze([task], completes_jobs=False)
        started = time.perf_counter()
        pairs = [
            pair
            for frame in batch.frames
            for pair in zip(ids.get(frame.task.frame_id, []), frame.detections, strict=False)
        ]
        tracks = objects_in_still([Sighting(i, 0, found) for i, found in pairs])
        self._finish_objects(media, tracks, _ms_since(started))

    def _analyze_video(self, media_id: int) -> None:
        with self._database.read() as session:
            media = session.scalars(
                select(Media).where(Media.id == media_id).options(selectinload(Media.sources))
            ).one()
            frames = session.execute(
                select(Frame.id, Frame.timestamp_ms)
                .where(Frame.media_id == media_id)
                .order_by(Frame.timestamp_ms)
            ).all()
        frame_ids = [frame_id for frame_id, _ in frames]
        timestamps = {frame_id: timestamp for frame_id, timestamp in frames}
        seen: list[tuple[int, list[Sighting]]] = []
        for start in range(0, len(frame_ids), _VIDEO_BATCH):
            if self._stop.is_set():
                return  # Still marked as analyzing, so the next start requeues it.
            tasks = [
                FrameTask(frame_id, media_id, load_rgb(self._storage.video_frame(frame_id)))
                for frame_id in frame_ids[start : start + _VIDEO_BATCH]
            ]
            batch, detection_ids = self._analyze(tasks, completes_jobs=False)
            for frame in batch.frames:
                timestamp = timestamps[frame.task.frame_id]
                clarity = sharpness(frame.task.image)
                ids = detection_ids.get(frame.task.frame_id, [])
                pairs = zip(ids, frame.detections, strict=False)
                seen.append((timestamp, [Sighting(i, timestamp, d, clarity) for i, d in pairs]))
        self._store_objects(media, seen)

    def _store_objects(self, media: Media, seen: list[tuple[int, list[Sighting]]]) -> None:
        """Join a video's detections into items and finish its job."""
        started = time.perf_counter()
        gaps = [later[0] - earlier[0] for earlier, later in itertools.pairwise(seen)]
        # The median: unchanged frames were skipped, which leaves some much longer gaps.
        interval = sorted(gaps)[len(gaps) // 2] if gaps else 0
        tracks = follow_objects(available_path(media), seen, interval)
        self._finish_objects(media, tracks, _ms_since(started))

    def _finish_objects(self, media: Media, tracks: list[Track], elapsed_ms: float) -> None:
        with self.commit_lock, self._database.write() as session:
            job = session.get(IndexJob, media.id)
            if job is None:
                return  # Deleted in the meantime.
            store_items(session, media.id, tracks)
            self._remember(session, media.id)
            job.timings_ms = {**job.timings_ms, "track": round(elapsed_ms, 1)}
            job.status, job.finished_at, job.error = JobStatus.INDEXED, utcnow(), None
        self._on_change()

    def _analyze(
        self, tasks: list[FrameTask], completes_jobs: bool = True
    ) -> tuple[BatchAnalysis, dict[int, list[int]]]:
        """Analyze and store; also returns the ids given to each frame's detections."""
        embedder, detector = self._vision.embedder, self._vision.detector
        batch = analyze_frames(self._vision, self._namer, tasks, self._preferences().detection)
        with self.commit_lock:
            if (embedder, detector) != (self._vision.embedder, self._vision.detector):
                raise _ModelsChanged
            # SQLite first: if we stop right after, startup adds the missing vectors.
            with self._database.write() as session:
                delta = store_batch(session, batch, embedder, detector, completes_jobs)
            for space, ids in delta.removed.items():
                self._indexes.remove(space, ids)
            for space, (ids, vectors) in delta.added.items():
                self._indexes.add(space, np.array(ids, dtype=np.int64), np.stack(vectors))
        self._on_change()
        return batch, delta.detection_ids

    def _decode(self, items: Sequence[Media]) -> list[tuple[Media, RgbArray, float]]:
        """Decode stills in parallel, failing the unreadable ones."""
        decoded = []
        with ThreadPoolExecutor(max_workers=_DECODE_THREADS) as pool:
            for media, outcome in zip(items, pool.map(_decode_still, items), strict=True):
                if isinstance(outcome, Exception):
                    self._fail(media.id, outcome)
                else:
                    decoded.append((media, *outcome))
        return decoded

    def _guarded(self, media_id: int, work: Callable[..., object], *args: Any) -> None:
        try:
            work(*args)
        except ModelsUnavailableError:
            self._release([media_id])
            raise
        except _ModelsChanged:
            self._release([media_id])
        except Exception as error:
            self._fail(media_id, error)

    def _release(self, media_ids: list[int]) -> None:
        with self._database.write() as session:
            session.execute(
                update(IndexJob)
                .where(IndexJob.media_id.in_(media_ids))
                .values(status=JobStatus.PREPARED, frames_done=0)
            )

    def _fail(self, media_id: int, error: Exception) -> None:
        expected = isinstance(error, VMEError)
        logger.warning(
            "Indexing failed",
            extra={"media_id": media_id, "error": str(error)},
            exc_info=None if expected else error,
        )
        message = str(error) if expected else f"Unexpected {type(error).__name__}: {error}"
        with self._database.write() as session:
            session.execute(
                update(IndexJob)
                .where(IndexJob.media_id == media_id)
                .values(status=JobStatus.FAILED, error=message[:1000], finished_at=utcnow())
            )
        self._on_change()


def _decode_still(media: Media) -> tuple[RgbArray, float] | Exception:
    started = time.perf_counter()
    try:
        return load_rgb(available_path(media)), _ms_since(started)
    except Exception as error:
        return error


def _ms_since(started: float) -> float:
    return (time.perf_counter() - started) * 1000
