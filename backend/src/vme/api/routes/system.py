from fastapi import APIRouter

import vme
from vme.api import schemas
from vme.api.convert import abbreviate_home, media_summary, occurrence
from vme.api.deps import ServicesDep
from vme.config import Preferences
from vme.db.models import ModelRole
from vme.search.filters import SearchFilters
from vme.vision.catalog import CATALOG, get_spec
from vme.vision.process import VisionProcess

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/overview")
def get_overview(services: ServicesDep) -> schemas.OverviewOut:
    recent = services.library.page(SearchFilters(), sort="imported", limit=12)
    return schemas.OverviewOut(
        totals=schemas.TotalsOut.model_validate(services.activity.totals()),
        recent=[media_summary(card) for card in recent.items],
        discoveries=[occurrence(o) for o in services.objects.recent_discoveries(12)],
    )


@router.get("/preferences")
def get_preferences(services: ServicesDep) -> Preferences:
    return services.preferences.get()


@router.put("/preferences")
def put_preferences(services: ServicesDep, body: Preferences) -> Preferences:
    services.update_preferences(body)
    return services.preferences.get()


@router.get("/models")
def list_models(services: ServicesDep) -> list[schemas.ModelOut]:
    active = services.preferences.get().models
    models = []
    for spec in CATALOG.values():
        status = services.downloads.status(spec)
        models.append(
            schemas.ModelOut(
                key=spec.key,
                role=spec.role.value,
                name=spec.name,
                description=spec.description,
                license=spec.license,
                size_bytes=spec.size_bytes,
                active=spec.key in (active.embedder, active.detector),
                state=status.state.value,
                downloaded_bytes=status.downloaded_bytes,
                error=status.error,
            )
        )
    return models


@router.post("/models/download", status_code=202)
def download_models(services: ServicesDep) -> None:
    """Fetch whichever of the active models are missing."""
    active = services.preferences.get().models
    services.downloads.start(
        [
            get_spec(active.embedder, ModelRole.EMBEDDER),
            get_spec(active.detector, ModelRole.DETECTOR),
        ]
    )


@router.get("/system")
def get_system(services: ServicesDep) -> schemas.SystemOut:
    vision = services.vision
    return schemas.SystemOut(
        version=vme.__version__,
        data_dir=abbreviate_home(str(services.settings.data_dir)),
        runtime=vision.runtime if isinstance(vision, VisionProcess) else {},
        storage_bytes=services.storage.usage(),
        indexes=[schemas.SpaceOut.model_validate(s) for s in services.indexes.status()],
        search_cache=schemas.CacheOut.model_validate(services.search.cache_stats()),
        maintenance=services.maintenance.running,
        maintenance_error=services.maintenance.last_error,
    )


@router.post("/system/rebuild-index", status_code=202)
def rebuild_index(services: ServicesDep) -> None:
    services.rebuild_index()


@router.post("/system/repair-index")
def repair_index(services: ServicesDep) -> list[schemas.SpaceOut]:
    """Compare the indexes with the database and fix any difference."""
    services.indexes.repair()
    services.search.invalidate()
    return [schemas.SpaceOut.model_validate(s) for s in services.indexes.status()]
