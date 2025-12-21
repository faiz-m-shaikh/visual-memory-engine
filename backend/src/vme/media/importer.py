"""Bringing files into the library: single uploads and in-place folder scans."""

import enum
import logging
import os
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from vme.db.models import FolderScan, IndexJob, Media, MediaKind, MediaSource, utcnow
from vme.db.session import Database
from vme.errors import ConflictError, InvalidMediaError, PathNotAllowedError
from vme.media import images, video
from vme.media.formats import SCANNED_EXTENSIONS, MediaFormat, identify
from vme.media.hashing import content_hash
from vme.media.storage import MediaStorage

logger = logging.getLogger(__name__)

_SCAN_BATCH = 32
_MAX_REPORTED_ERRORS = 100


class ImportOutcome(enum.StrEnum):
    IMPORTED = "imported"
    DUPLICATE = "duplicate"
    UNCHANGED = "unchanged"


@dataclass(frozen=True, slots=True)
class ImportResult:
    media_id: int
    outcome: ImportOutcome


@dataclass(frozen=True, slots=True)
class InspectedFile:
    """Everything learned from a file before touching the database."""

    format: MediaFormat
    content_hash: str
    size_bytes: int
    mtime_ns: int
    width: int
    height: int
    duration_ms: int | None
    fps: float | None
    captured_at: datetime
    captured_at_source: str


@dataclass(slots=True)
class _ScanTally:
    imported: int = 0
    duplicates: int = 0
    unchanged: int = 0
    failed: int = 0
    errors: list[dict[str, str]] = field(default_factory=list)

    def count(self, outcome: ImportOutcome) -> None:
        if outcome is ImportOutcome.IMPORTED:
            self.imported += 1
        elif outcome is ImportOutcome.DUPLICATE:
            self.duplicates += 1
        else:
            self.unchanged += 1

    def fail(self, name: str, reason: str) -> None:
        self.failed += 1
        if len(self.errors) < _MAX_REPORTED_ERRORS:
            self.errors.append({"file": name, "reason": reason})


def inspect_file(path: Path, fallback_date: datetime | None = None) -> InspectedFile:
    stat = path.stat()
    if stat.st_size == 0:
        raise InvalidMediaError("File is empty")
    media_format = identify(path)
    info: images.ImageInfo | video.VideoInfo
    if media_format.kind is MediaKind.IMAGE:
        info = images.read_info(path)
        duration_ms, fps = None, None
    else:
        info = video.read_info(path)
        duration_ms, fps = info.duration_ms, info.fps
    if info.captured_at:
        captured_at, source = info.captured_at, "metadata"
    else:
        captured_at = fallback_date or datetime.fromtimestamp(stat.st_mtime, UTC)
        source = "file"
    return InspectedFile(
        format=media_format,
        content_hash=content_hash(path),
        size_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        width=info.width,
        height=info.height,
        duration_ms=duration_ms,
        fps=fps,
        captured_at=captured_at,
        captured_at_source=source,
    )


class MediaImporter:
    def __init__(
        self,
        database: Database,
        storage: MediaStorage,
        import_roots: list[Path],
        data_dir: Path,
        on_queued: Callable[[], None],
        delete_media: Callable[[list[int]], int],
    ) -> None:
        self._database = database
        self._storage = storage
        self._import_roots = import_roots
        self._data_dir = data_dir
        self._on_queued = on_queued
        self._delete_media = delete_media
        self._scan_guard = threading.Lock()
        self._stop = threading.Event()
        self._scan_thread: threading.Thread | None = None

    def import_upload(
        self,
        incoming: Path,
        filename: str,
        last_modified: datetime | None = None,
    ) -> ImportResult:
        """Take ownership of an uploaded temporary file."""
        inspected = inspect_file(incoming, fallback_date=last_modified)
        with self._database.read() as session:
            existing = _find_by_hash(session, inspected.content_hash)
        if existing is not None:
            incoming.unlink()
            return ImportResult(existing, ImportOutcome.DUPLICATE)

        stored = self._storage.adopt_original(
            incoming, inspected.content_hash, inspected.format.extension
        )
        with self._database.write() as session:
            media_id, created, _ = _register(session, inspected, stored, filename, managed=True)
            media = session.get_one(Media, media_id)
            # Picked by hand, so it is about something that matters.
            media.remembered = True
        self._on_queued()
        outcome = ImportOutcome.IMPORTED if created else ImportOutcome.DUPLICATE
        return ImportResult(media_id, outcome)

    def resolve_folder(self, raw_path: str) -> Path:
        """Validate a user-supplied folder against the configured import roots."""
        path = Path(raw_path.strip()).expanduser()
        if not path.is_absolute():
            raise PathNotAllowedError("Enter the full path of a folder")
        path = path.resolve()
        # Checked before existence so the response does not reveal what is outside the roots.
        if not any(path.is_relative_to(root) for root in self._import_roots):
            raise PathNotAllowedError(
                "That folder is outside the locations this app may import from"
            )
        if not path.is_dir():
            raise PathNotAllowedError("That folder does not exist")
        if path.is_relative_to(self._data_dir):
            raise PathNotAllowedError("That folder holds this application's own data")
        return path

    def start_scan(self, raw_path: str) -> int:
        root = self.resolve_folder(raw_path)
        if not self._scan_guard.acquire(blocking=False):
            raise ConflictError("A folder import is already running")
        try:
            with self._database.write() as session:
                scan = FolderScan(path=str(root), errors=[])
                session.add(scan)
                session.flush()
                scan_id = scan.id
            self._scan_thread = threading.Thread(
                target=self._run_scan, args=(scan_id, root), name="folder-scan", daemon=True
            )
            self._scan_thread.start()
        except BaseException:
            self._scan_guard.release()
            raise
        return scan_id

    def wait_for_scan(self, timeout: float | None = None) -> None:
        if self._scan_thread:
            self._scan_thread.join(timeout)

    def recover_interrupted_scans(self) -> None:
        with self._database.write() as session:
            session.execute(
                update(FolderScan)
                .where(FolderScan.status == "running")
                .values(status="interrupted", finished_at=utcnow())
            )

    def close(self) -> None:
        self._stop.set()
        self.wait_for_scan(timeout=10)

    def _run_scan(self, scan_id: int, root: Path) -> None:
        tally = _ScanTally()
        status = "completed"
        try:
            files = list(walk_media_files(root, exclude=self._data_dir))
            self._save_scan(scan_id, tally, found=len(files))
            # Hashing and header parsing release the GIL, so threads help here.
            with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
                for start in range(0, len(files), _SCAN_BATCH):
                    if self._stop.is_set():
                        status = "interrupted"
                        break
                    self._import_batch(files[start : start + _SCAN_BATCH], root, pool, tally)
                    self._save_scan(scan_id, tally)
        except Exception as error:
            logger.exception("Folder scan failed", extra={"scan_id": scan_id})
            status = "failed"
            tally.fail("", str(error))
        finally:
            self._save_scan(scan_id, tally, status=status)
            self._scan_guard.release()
        logger.info(
            "Folder scan finished",
            extra={"scan_id": scan_id, "status": status, "imported": tally.imported},
        )

    def _import_batch(
        self, files: list[Path], root: Path, pool: ThreadPoolExecutor, tally: _ScanTally
    ) -> None:
        with self._database.read() as session:
            known = {
                row.path: (row.size_bytes, row.mtime_ns)
                for row in session.execute(
                    select(MediaSource.path, MediaSource.size_bytes, MediaSource.mtime_ns).where(
                        MediaSource.path.in_([str(f) for f in files])
                    )
                )
            }

        changed = []
        for path in files:
            if known.get(str(path)) == _fingerprint(path):
                tally.count(ImportOutcome.UNCHANGED)
            else:
                changed.append(path)

        ready: list[tuple[Path, InspectedFile]] = []
        for path, result in zip(changed, pool.map(_try_inspect, changed), strict=True):
            if isinstance(result, InspectedFile):
                ready.append((path, result))
            else:
                tally.fail(str(path.relative_to(root)), str(result))
        if not ready:
            return

        orphaned = []
        with self._database.write() as session:
            for path, inspected in ready:
                _, created, orphan = _register(session, inspected, path, path.name, managed=False)
                tally.count(ImportOutcome.IMPORTED if created else ImportOutcome.DUPLICATE)
                if orphan is not None:
                    orphaned.append(orphan)
        if orphaned:
            self._delete_media(orphaned)
        self._on_queued()

    def _save_scan(
        self,
        scan_id: int,
        tally: _ScanTally,
        found: int | None = None,
        status: str | None = None,
    ) -> None:
        with self._database.write() as session:
            scan = session.get_one(FolderScan, scan_id)
            scan.imported, scan.duplicates = tally.imported, tally.duplicates
            scan.unchanged, scan.failed = tally.unchanged, tally.failed
            scan.errors = list(tally.errors)
            if found is not None:
                scan.found = found
            if status is not None:
                scan.status, scan.finished_at = status, utcnow()


def walk_media_files(root: Path, exclude: Path) -> Iterator[Path]:
    """Candidate files under `root`, without hidden entries or symlinks.

    Skipping symlinks keeps a scan inside the approved root and free of cycles.
    """
    for directory, subdirectories, filenames in os.walk(root, followlinks=False):
        here = Path(directory)
        subdirectories[:] = sorted(
            d for d in subdirectories if not d.startswith(".") and here / d != exclude
        )
        for name in sorted(filenames):
            path = here / name
            if (
                not name.startswith(".")
                and path.suffix.lower() in SCANNED_EXTENSIONS
                and not path.is_symlink()
            ):
                yield path


def _try_inspect(path: Path) -> InspectedFile | Exception:
    try:
        return inspect_file(path)
    except (InvalidMediaError, OSError) as error:
        return error


def _fingerprint(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


def _find_by_hash(session: Session, digest: str) -> int | None:
    return session.scalar(select(Media.id).where(Media.content_hash == digest))


def _register(
    session: Session, inspected: InspectedFile, path: Path, filename: str, *, managed: bool
) -> tuple[int, bool, int | None]:
    """Record a file. Returns (media id, whether it is new, media id left without files).

    The last value is set when a file was edited in place: its path now belongs to
    different content, and the old content may no longer exist anywhere.
    """
    media_id = _find_by_hash(session, inspected.content_hash)
    created = media_id is None
    if media_id is None:
        media = Media(
            kind=inspected.format.kind,
            filename=filename,
            mime_type=inspected.format.mime_type,
            content_hash=inspected.content_hash,
            size_bytes=inspected.size_bytes,
            width=inspected.width,
            height=inspected.height,
            duration_ms=inspected.duration_ms,
            fps=inspected.fps,
            captured_at=inspected.captured_at,
            captured_at_source=inspected.captured_at_source,
            remembered=inspected.format.kind is MediaKind.VIDEO,
        )
        media.job = IndexJob(timings_ms={})
        session.add(media)
        session.flush()
        media_id = media.id

    source = session.scalar(select(MediaSource).where(MediaSource.path == str(path)))
    if source is None:
        source = MediaSource(path=str(path))
        session.add(source)
        previous_owner = None
    else:
        previous_owner = source.media_id
    source.media_id = media_id
    source.managed = managed
    source.size_bytes = inspected.size_bytes
    source.mtime_ns = inspected.mtime_ns
    session.flush()

    if previous_owner is None or previous_owner == media_id:
        return media_id, created, None
    remaining = session.scalar(
        select(func.count()).select_from(MediaSource).where(MediaSource.media_id == previous_owner)
    )
    return media_id, created, None if remaining else previous_owner
