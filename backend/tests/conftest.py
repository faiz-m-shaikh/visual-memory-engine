from pathlib import Path

import pytest

from fakes import FakeVision
from vme.config import Settings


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
