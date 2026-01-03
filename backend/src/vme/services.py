"""Builds the application's services and owns their lifecycle."""

import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

from vme.config import Preferences, Settings
from vme.db.models import ModelRole
from vme.db.preferences import PreferenceStore
from vme.db.session import Database
from vme.errors import ConflictError
from vme.indexing.manager import IndexManager
from vme.indexing.worker import IndexingWorker
from vme.library.activity import ActivityLog
from vme.library.collections import CollectionStore
from vme.library.media import MediaLibrary
from vme.library.memory import Memory
from vme.library.objects import ObjectCatalog
from vme.live import LiveSession, LiveSessions
from vme.media.importer import MediaImporter
from vme.media.storage import MediaStorage
from vme.search.service import SearchService
from vme.vision.catalog import get_spec
from vme.vision.downloads import DownloadManager, ModelStore
from vme.vision.naming import Namer
from vme.vision.process import VisionProcess
from vme.vision.types import VisionBackend

logger = logging.getLogger(__name__)


class Services:
    def __init__(self, settings: Settings, vision: VisionBackend | None = None) -> None:
        self.settings = settings
        settings.paths.create()
        self.database = Database(settings.paths.database)
        self.database.initialize()
        self.preferences = PreferenceStore(self.database)
        self.storage = MediaStorage(settings.paths)
        self.models = ModelStore(settings.paths.models)

        current = self.preferences.get()
        self.vision = vision or VisionProcess(
            self.models,
            get_spec(current.models.embedder, ModelRole.EMBEDDER),
            get_spec(current.models.detector, ModelRole.DETECTOR),
            settings.device,
        )
        self.indexes = IndexManager(
            self.database, settings.paths.indexes, self.vision.embedder, current.index
        )
        self.search = SearchService(self.database, self.vision, self.indexes, self.preferences.get)
        self.memory = Memory(self.database, self.vision, on_change=self.search.invalidate)
        self.worker = IndexingWorker(
            self.database,
            self.storage,
            self.vision,
            self.indexes,
            self.preferences.get,
            on_change=self.search.invalidate,
            remember=self.memory.remember,
        )
        self.library = MediaLibrary(
            self.database,
            self.storage,
            self.indexes,
            self.worker.commit_lock,
            on_change=self.memory.tidy,
        )
        self.importer = MediaImporter(
            self.database,
            self.storage,
            settings.import_roots,
            settings.data_dir,
            on_queued=self.worker.notify,
            delete_media=self.library.delete,
        )
        self.downloads = DownloadManager(self.models, on_ready=self.worker.notify)
        self.objects = ObjectCatalog(self.database)
        self.collections = CollectionStore(self.database)
        self.activity = ActivityLog(self.database)
        self.maintenance = MaintenanceRunner()
        namer = Namer(self.vision)
        self.live = LiveSessions(
            lambda: LiveSession(
                self.vision,
                namer,
                self.memory,
                lambda: self.preferences.get().detection.min_confidence,
            )
        )

    def start(self) -> None:
        self.importer.recover_interrupted_scans()
        self.indexes.open()
        self.worker.start()
        if isinstance(self.vision, VisionProcess):
            threading.Thread(target=self.vision.warm_up, name="model-warm-up", daemon=True).start()

    def close(self) -> None:
        self.live.close()
        self.importer.close()
        self.worker.close()
        self.maintenance.close()
        self.indexes.flush()
        if isinstance(self.vision, VisionProcess):
            self.vision.close()
        self.database.dispose()

    def update_preferences(self, updated: Preferences) -> None:
        """Save preferences and apply whatever they affect."""
        embedder = get_spec(updated.models.embedder, ModelRole.EMBEDDER)
        detector = get_spec(updated.models.detector, ModelRole.DETECTOR)
        previous = self.preferences.get()
        models_changed = updated.models != previous.models
        index_changed = updated.index != previous.index
        if (models_changed or index_changed) and self.maintenance.running:
            raise ConflictError("The index is being rebuilt; try again when it has finished")

        self.preferences.save(updated)
        if models_changed or index_changed:
            with self.worker.commit_lock:
                if models_changed and isinstance(self.vision, VisionProcess):
                    self.vision.use_models(embedder, detector)
                self.indexes.configure(self.vision.embedder, updated.index)
            self.maintenance.run("Applying index settings", self.indexes.restructure)
        if models_changed:
            self.worker.reanalyze_all()
        self.search.invalidate()

    def rebuild_index(self) -> None:
        def rebuild() -> None:
            elapsed = self.indexes.rebuild()
            self.search.invalidate()
            logger.info("Index rebuilt", extra={"seconds": round(elapsed, 2)})

        self.maintenance.run("Rebuilding the index", rebuild)


class MaintenanceRunner:
    """Runs one long index operation at a time, off the request thread."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="maintenance")
        self._lock = threading.Lock()
        self._task: Future[None] | None = None
        self._name: str | None = None
        self._error: str | None = None

    @property
    def running(self) -> str | None:
        """Description of the operation in progress, if any."""
        with self._lock:
            return self._name if self._task and not self._task.done() else None

    @property
    def last_error(self) -> str | None:
        return self._error

    def run(self, name: str, work: Callable[[], None]) -> None:
        with self._lock:
            if self._task and not self._task.done():
                raise ConflictError(f"{self._name} is still in progress")
            self._name, self._error = name, None
            self._task = self._pool.submit(self._guard, name, work)

    def wait(self) -> None:
        if self._task:
            self._task.result()

    def close(self) -> None:
        self._pool.shutdown(wait=True)

    def _guard(self, name: str, work: Callable[[], None]) -> None:
        try:
            work()
        except Exception as error:
            logger.exception("Maintenance failed", extra={"operation": name})
            self._error = f"{name} failed: {error}"
