from typing import Annotated

from fastapi import APIRouter, Query

from vme.api import schemas
from vme.api.convert import abbreviate_home, media_summary
from vme.api.deps import ServicesDep
from vme.library.activity import JobGroup

router = APIRouter(prefix="/api/indexing", tags=["indexing"])


@router.get("")
def get_activity(services: ServicesDep) -> schemas.ActivityOut:
    return schemas.ActivityOut(
        counts=services.activity.status_counts(),
        paused=services.worker.paused,
        models_ready=services.vision.is_ready(),
        blocked_reason=services.worker.blocked_reason,
        maintenance=services.maintenance.running,
        stage_timings_ms=services.activity.stage_timings(),
    )


@router.get("/jobs")
def list_jobs(
    services: ServicesDep,
    group: JobGroup = "active",
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> schemas.JobPageOut:
    cards, total = services.activity.jobs(group, offset, limit)
    return schemas.JobPageOut(
        items=[
            schemas.JobOut(
                media=media_summary(card),
                attempts=card.job.attempts,
                queued_at=card.job.queued_at,
                started_at=card.job.started_at,
                finished_at=card.job.finished_at,
                timings_ms=card.job.timings_ms,
            )
            for card in cards
        ],
        total=total,
    )


@router.post("/retry")
def retry_failed(services: ServicesDep, body: schemas.MediaIds | None = None) -> schemas.CountOut:
    """Requeue the given failed items, or all of them when no body is sent."""
    return schemas.CountOut(count=services.worker.retry(body.media_ids if body else None))


@router.post("/pause", status_code=204)
def pause(services: ServicesDep) -> None:
    services.worker.pause()


@router.post("/resume", status_code=204)
def resume(services: ServicesDep) -> None:
    services.worker.resume()


@router.post("/reprocess", status_code=204)
def reprocess(services: ServicesDep, body: schemas.ReprocessIn) -> None:
    services.worker.reanalyze_all(resample_videos=body.resample_videos)


@router.get("/scans")
def list_scans(
    services: ServicesDep, limit: Annotated[int, Query(ge=1, le=50)] = 10
) -> list[schemas.ScanOut]:
    scans = [schemas.ScanOut.model_validate(scan) for scan in services.activity.scans(limit)]
    return [scan.model_copy(update={"path": abbreviate_home(scan.path)}) for scan in scans]


@router.post("/scans", status_code=202)
def start_scan(services: ServicesDep, body: schemas.FolderIn) -> schemas.CountOut:
    """Import a folder in place. Returns the scan id as `count`."""
    return schemas.CountOut(count=services.importer.start_scan(body.path))
