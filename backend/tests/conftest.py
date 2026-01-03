from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from fakes import FakeVision
from vme.config import Settings
from vme.services import Services


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", import_roots=[tmp_path / "photos"], _env_file=None)


@pytest.fixture
def photos(tmp_path: Path) -> Path:
    folder = tmp_path / "photos"
    folder.mkdir()
    return folder


@pytest.fixture
def vision() -> FakeVision:
    return FakeVision()


@pytest.fixture
def services(settings: Settings, vision: FakeVision) -> Iterator[Services]:
    """Services without the background worker, so tests decide when indexing runs."""
    built = Services(settings, vision)
    built.indexes.open()
    yield built
    built.close()


@pytest.fixture
def import_folder(services: Services) -> Callable[[Path], None]:
    def run(folder: Path) -> None:
        services.importer.start_scan(str(folder))
        services.importer.wait_for_scan(timeout=30)
        services.worker.run_until_idle()

    return run
