"""Configuration.

`Settings` is fixed for the life of the process and comes from the environment.
`Preferences` can be changed from the UI at runtime and is stored in the database.
"""

from functools import cached_property
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VME_", env_file=".env", extra="ignore")

    data_dir: Path = Path.home() / ".visual-memory-engine"
    # Lets several libraries (or benchmark runs) share one set of weights.
    models_dir: Path | None = None
    host: str = "127.0.0.1"
    port: int = 8765
    import_roots: list[Path] = Field(default_factory=lambda: [Path.home()])
    device: Literal["auto", "cpu"] = "auto"
    max_upload_bytes: int = 4 * 1024**3
    log_level: str = "INFO"
    log_json: bool = False
    dev_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    frontend_dist: Path | None = None

    @field_validator("data_dir")
    @classmethod
    def _absolute_data_dir(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @field_validator("import_roots")
    @classmethod
    def _absolute_roots(cls, value: list[Path]) -> list[Path]:
        return [root.expanduser().resolve() for root in value]

    @cached_property
    def paths(self) -> "DataPaths":
        return DataPaths(self.data_dir, self.models_dir)


class DataPaths:
    """Layout of the application's data directory."""

    def __init__(self, root: Path, models: Path | None = None) -> None:
        self.root = root
        self.database = root / "library.db"
        self.originals = root / "originals"
        self.frames = root / "frames"
        self.thumbnails = root / "thumbnails"
        self.previews = root / "previews"
        self.indexes = root / "indexes"
        self.models = models.expanduser().resolve() if models else root / "models"
        self.incoming = root / "incoming"

    def create(self) -> None:
        for directory in (
            self.root,
            self.originals,
            self.frames,
            self.thumbnails,
            self.previews,
            self.indexes,
            self.models,
            self.incoming,
        ):
            directory.mkdir(parents=True, exist_ok=True)


class ModelPreferences(BaseModel):
    embedder: str = "clip-vit-b-32"
    detector: str = "owlv2-base"


class VideoPreferences(BaseModel):
    sample_interval_s: float = Field(0.3, ge=0.2, le=60)
    max_frames: int = Field(400, ge=1, le=5000)
    skip_static_frames: bool = True


class DetectionPreferences(BaseModel):
    min_confidence: float = Field(0.35, ge=0.05, le=0.95)
    embed_regions: bool = True
    max_regions_per_frame: int = Field(20, ge=1, le=50)


class IndexPreferences(BaseModel):
    mode: Literal["auto", "exact", "hnsw"] = "auto"
    # Exact search is a few milliseconds up to here, a small part of a whole request,
    # so an approximate index is not worth its build time and lost recall any sooner.
    hnsw_min_vectors: int = Field(100_000, ge=0)
    hnsw_m: int = Field(32, ge=4, le=64)
    hnsw_ef_construction: int = Field(200, ge=16, le=800)
    hnsw_ef_search: int = Field(128, ge=8, le=2048)


class RankingWeights(BaseModel):
    """Relative weights; ranking normalizes over the signals a query activates.

    Defaults come from the caption and object retrieval evaluation in
    `benchmarks/evaluate_ranking.py`.
    """

    semantic: float = Field(0.4, ge=0, le=1)
    region: float = Field(0.4, ge=0, le=1)
    objects: float = Field(0.2, ge=0, le=1)

    @model_validator(mode="after")
    def _some_weight(self) -> "RankingWeights":
        if self.semantic + self.region <= 0:
            raise ValueError("Semantic and region weights cannot both be zero")
        return self


class DuplicatePreferences(BaseModel):
    max_distance: int = Field(6, ge=0, le=12)


class Preferences(BaseModel):
    models: ModelPreferences = ModelPreferences()
    video: VideoPreferences = VideoPreferences()
    detection: DetectionPreferences = DetectionPreferences()
    index: IndexPreferences = IndexPreferences()
    ranking: RankingWeights = RankingWeights()
    duplicates: DuplicatePreferences = DuplicatePreferences()
