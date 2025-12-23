"""Model weight storage and first-run downloads."""

import enum
import functools
import hashlib
import logging
import shutil
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path

import httpx

from vme.errors import ModelsUnavailableError
from vme.vision.catalog import ModelSpec

logger = logging.getLogger(__name__)

_CHUNK = 1024 * 1024
_ATTEMPTS = 3
_DISK_MARGIN = 200 * 1024 * 1024

ProgressCallback = Callable[[int], None]


class DownloadState(enum.StrEnum):
    MISSING = "missing"
    QUEUED = "queued"
    DOWNLOADING = "downloading"
    READY = "ready"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class DownloadStatus:
    state: DownloadState
    downloaded_bytes: int = 0
    error: str | None = None


class ModelStore:
    def __init__(self, directory: Path, client: httpx.Client | None = None) -> None:
        self._directory = directory
        self._client = client

    def path(self, spec: ModelSpec) -> Path:
        return self._directory / spec.filename

    def is_ready(self, spec: ModelSpec) -> bool:
        # The hash is verified once, before the file gets its final name.
        path = self.path(spec)
        return path.is_file() and path.stat().st_size == spec.size_bytes

    def fetch(self, spec: ModelSpec, on_progress: ProgressCallback = lambda _: None) -> Path:
        """Download with resume, verify, then move into place."""
        if self.is_ready(spec):
            return self.path(spec)
        self._directory.mkdir(parents=True, exist_ok=True)
        partial = self._directory / f"{spec.filename}.partial"
        have = partial.stat().st_size if partial.exists() else 0
        if shutil.disk_usage(self._directory).free < spec.size_bytes - have + _DISK_MARGIN:
            raise ModelsUnavailableError(f"Not enough free disk space for {spec.name}")

        for attempt in range(1, _ATTEMPTS + 1):
            try:
                self._transfer(spec, partial, on_progress)
                break
            except httpx.HTTPError as error:
                logger.warning(
                    "Model download interrupted",
                    extra={"model": spec.key, "attempt": attempt, "error": repr(error)},
                )
                if attempt == _ATTEMPTS:
                    raise ModelsUnavailableError(
                        f"Could not download {spec.name}. Check the internet connection and "
                        "try again; the download resumes where it stopped."
                    ) from error

        if _sha256(partial) != spec.sha256:
            partial.unlink()
            raise ModelsUnavailableError(
                f"{spec.name} failed its integrity check and was discarded"
            )
        partial.replace(self.path(spec))
        return self.path(spec)

    def _transfer(self, spec: ModelSpec, partial: Path, on_progress: ProgressCallback) -> None:
        offset = partial.stat().st_size if partial.exists() else 0
        if offset >= spec.size_bytes:
            on_progress(offset)
            return
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        client = self._client or httpx.Client(timeout=30, follow_redirects=True)
        try:
            with client.stream("GET", spec.url, headers=headers) as response:
                response.raise_for_status()
                resumed = response.status_code == httpx.codes.PARTIAL_CONTENT
                done = offset if resumed else 0
                with partial.open("ab" if resumed else "wb") as output:
                    for chunk in response.iter_bytes(_CHUNK):
                        output.write(chunk)
                        done += len(chunk)
                        on_progress(done)
        finally:
            if self._client is None:
                client.close()


class DownloadManager:
    """Runs downloads on one background thread and reports their progress."""

    def __init__(self, store: ModelStore, on_ready: Callable[[], None]) -> None:
        self._store = store
        self._on_ready = on_ready
        self._lock = threading.Lock()
        self._statuses: dict[str, DownloadStatus] = {}
        self._active = False

    def status(self, spec: ModelSpec) -> DownloadStatus:
        with self._lock:
            tracked = self._statuses.get(spec.key)
        if self._store.is_ready(spec):
            return DownloadStatus(DownloadState.READY, spec.size_bytes)
        return tracked or DownloadStatus(DownloadState.MISSING)

    def start(self, specs: Iterable[ModelSpec]) -> None:
        """Queue any missing models. Does nothing while a download is already running."""
        pending = [spec for spec in specs if not self._store.is_ready(spec)]
        with self._lock:
            if self._active or not pending:
                return
            self._active = True
            for spec in pending:
                self._statuses[spec.key] = DownloadStatus(DownloadState.QUEUED)
        threading.Thread(
            target=self._run, args=(pending,), name="model-download", daemon=True
        ).start()

    def _run(self, specs: list[ModelSpec]) -> None:
        try:
            for spec in specs:
                self._set(spec, DownloadStatus(DownloadState.DOWNLOADING))
                try:
                    self._store.fetch(spec, functools.partial(self._progress, spec))
                except (ModelsUnavailableError, OSError) as error:
                    logger.error("Model download failed", extra={"model": spec.key})
                    self._set(spec, DownloadStatus(DownloadState.FAILED, error=str(error)))
                else:
                    self._set(spec, DownloadStatus(DownloadState.READY, spec.size_bytes))
        finally:
            with self._lock:
                self._active = False
            self._on_ready()

    def _progress(self, spec: ModelSpec, done: int) -> None:
        with self._lock:
            self._statuses[spec.key] = replace(self._statuses[spec.key], downloaded_bytes=done)

    def _set(self, spec: ModelSpec, status: DownloadStatus) -> None:
        with self._lock:
            self._statuses[spec.key] = status


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
