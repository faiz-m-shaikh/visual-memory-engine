"""Runs the models in a child process.

PyTorch and FAISS each bundle their own OpenMP runtime. On macOS, loading both in
one process aborts it, and the documented override can silently corrupt results.
Keeping torch in a child process avoids that. It also keeps inference from holding
the API server's GIL, and a native crash in a model costs one request, not the app.

One trap: `spawn` re-imports the parent's `__main__` module in the child. Entry points
must therefore import FAISS-dependent code inside a function, never at module level.
The child checks for this and refuses to start.
"""

import logging
import multiprocessing as mp
import os
import signal
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, cast

from vme.errors import InferenceError, ModelsUnavailableError
from vme.vision.catalog import ModelSpec
from vme.vision.downloads import ModelStore
from vme.vision.types import DetectedObject, ModelIdentity, RgbArray, Vectors

logger = logging.getLogger(__name__)

_REPLY_TIMEOUT_S = 180
_START_TIMEOUT_S = 180


@dataclass(frozen=True, slots=True)
class _ChildConfig:
    embedder: ModelSpec
    embedder_weights: Path
    detector: ModelSpec
    detector_weights: Path
    device: str


class PriorityGate:
    """A mutex that lets interactive callers in ahead of waiting background ones."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._busy = False
        self._interactive_waiting = 0

    @contextmanager
    def hold(self, *, interactive: bool) -> Iterator[None]:
        with self._condition:
            if interactive:
                self._interactive_waiting += 1
                try:
                    self._condition.wait_for(lambda: not self._busy)
                finally:
                    self._interactive_waiting -= 1
            else:
                self._condition.wait_for(lambda: not self._busy and not self._interactive_waiting)
            self._busy = True
        try:
            yield
        finally:
            with self._condition:
                self._busy = False
                self._condition.notify_all()


class VisionProcess:
    """`VisionBackend` implementation that forwards calls to the child process."""

    def __init__(
        self, store: ModelStore, embedder: ModelSpec, detector: ModelSpec, device: str = "auto"
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._detector = detector
        self._device = device
        self._gate = PriorityGate()
        self._process: Any = None
        self._connection: Connection | None = None
        self._runtime: dict[str, str] = {}

    @property
    def embedder(self) -> ModelIdentity:
        return self._embedder.identity

    @property
    def detector(self) -> ModelIdentity:
        return self._detector.identity

    @property
    def runtime(self) -> dict[str, str]:
        """Devices in use, known once the models have loaded."""
        return dict(self._runtime)

    def is_ready(self) -> bool:
        return self._store.is_ready(self._embedder) and self._store.is_ready(self._detector)

    def embed_images(self, images: Sequence[RgbArray], *, interactive: bool = False) -> Vectors:
        return cast(Vectors, self._call("embed_images", list(images), interactive=interactive))

    def embed_texts(self, texts: Sequence[str]) -> Vectors:
        return cast(Vectors, self._call("embed_texts", list(texts), interactive=True))

    def detect(
        self, images: Sequence[RgbArray], min_confidence: float, *, live: bool = False
    ) -> list[list[DetectedObject]]:
        found = self._call("detect", list(images), min_confidence, live, interactive=live)
        return cast(list[list[DetectedObject]], found)

    def use_models(self, embedder: ModelSpec, detector: ModelSpec) -> None:
        with self._gate.hold(interactive=True):
            if (embedder, detector) != (self._embedder, self._detector):
                self._shut_down()
                self._embedder, self._detector = embedder, detector

    def warm_up(self) -> None:
        """Load the models now, so the first search does not wait several seconds for it."""
        if not self.is_ready():
            return
        with self._gate.hold(interactive=False):
            try:
                self._ensure_started()
            except ModelsUnavailableError as error:
                logger.error("Could not load the models", extra={"error": str(error)})

    def close(self) -> None:
        with self._gate.hold(interactive=True):
            self._shut_down()

    def _call(self, method: str, *args: Any, interactive: bool = False) -> Any:
        if not self.is_ready():
            raise ModelsUnavailableError("Model weights have not been downloaded yet")
        with self._gate.hold(interactive=interactive):
            connection = self._ensure_started()
            try:
                connection.send((method, args))
                if not connection.poll(_REPLY_TIMEOUT_S):
                    raise TimeoutError
                succeeded, payload = connection.recv()
            except (EOFError, OSError, TimeoutError) as error:
                exit_code = self._process.exitcode if self._process else None
                logger.error(
                    "Inference process lost", extra={"method": method, "exit_code": exit_code}
                )
                self._shut_down()
                raise InferenceError("The inference process stopped unexpectedly") from error
        if not succeeded:
            raise InferenceError(payload)
        return payload

    def _ensure_started(self) -> Connection:
        if self._connection is not None and self._process.is_alive():
            return self._connection
        self._shut_down()
        config = _ChildConfig(
            self._embedder,
            self._store.path(self._embedder),
            self._detector,
            self._store.path(self._detector),
            self._device,
        )
        # Spawn, not fork: forking a threaded process that has touched native
        # libraries is unsafe, and would bring FAISS along into the child.
        context = mp.get_context("spawn")
        parent, child = context.Pipe()
        self._process = context.Process(
            target=_serve, args=(child, config), name="vme-inference", daemon=True
        )
        self._process.start()
        child.close()
        self._connection = parent
        try:
            if not parent.poll(_START_TIMEOUT_S):
                raise ModelsUnavailableError("The models took too long to load")
            loaded, outcome = parent.recv()
        except (EOFError, OSError) as error:
            self._process.join(timeout=3)
            exit_code = self._process.exitcode
            self._shut_down()
            raise ModelsUnavailableError(
                f"The inference process crashed while starting (exit code {exit_code})"
            ) from error
        except ModelsUnavailableError:
            self._shut_down()
            raise
        if not loaded:
            self._shut_down()
            raise ModelsUnavailableError(f"The models could not be loaded: {outcome}")
        self._runtime = outcome
        logger.info("Inference process ready", extra={"pid": self._process.pid, **outcome})
        return parent

    def _shut_down(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        if self._process is not None:
            # A closed pipe is the child's cue to exit; insist if it is stuck.
            self._process.join(timeout=3)
            if self._process.is_alive():
                self._process.kill()
                self._process.join()
            self._process = None
        self._runtime = {}


class _Models:
    """The child's side of the interface: both models, loaded and ready."""

    def __init__(self, config: _ChildConfig) -> None:
        if "faiss" in sys.modules:
            raise RuntimeError("FAISS was imported by the parent's __main__ module")
        from vme.vision.openclip import OpenClipEmbedder
        from vme.vision.owlv2 import Owlv2Detector
        from vme.vision.yolox import YoloxDetector

        embedder = OpenClipEmbedder(
            config.embedder.architecture, config.embedder_weights, config.device
        )
        detector_class = Owlv2Detector if config.detector.architecture == "owlv2" else YoloxDetector
        detector = detector_class(
            config.detector_weights, config.detector.input_size, config.device
        )
        self.runtime = {
            "embedder": embedder.device.type,
            "detector": detector.provider.removesuffix("ExecutionProvider").lower(),
        }
        self._methods: dict[str, Callable[..., Any]] = {
            "embed_images": embedder.embed_images,
            "embed_texts": embedder.embed_texts,
            "detect": detector.detect,
        }

    def call(self, method: str, args: tuple[Any, ...]) -> Any:
        return self._methods[method](*args)


def _serve(connection: Connection, config: _ChildConfig) -> None:
    # Ctrl-C reaches the whole process group; shutdown is the parent's decision.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Weights are always local files by now, so nothing here may reach the network.
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        models = _Models(config)
    except Exception as error:
        connection.send((False, f"{type(error).__name__}: {error}"))
        return
    connection.send((True, models.runtime))
    while True:
        try:
            method, args = connection.recv()
        except (EOFError, OSError):
            return
        try:
            reply = (True, models.call(method, args))
        except Exception as error:
            reply = (False, f"{type(error).__name__}: {error}")
        try:
            connection.send(reply)
        except OSError:
            return
