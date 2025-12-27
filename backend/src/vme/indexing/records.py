"""Writes analysis results to SQLite and advances the matching jobs."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from sqlalchemy import ColumnElement, delete, select
from sqlalchemy.orm import Session

from vme.db.models import (
    Detection,
    Embedding,
    EmbeddingKind,
    Frame,
    IndexJob,
    JobStatus,
    ModelRole,
    VisionModel,
    utcnow,
)
from vme.indexing.analysis import BatchAnalysis, FrameAnalysis
from vme.vision.types import ModelIdentity, Vectors

VectorIds = dict[EmbeddingKind, list[int]]


@dataclass(frozen=True, slots=True)
class IndexDelta:
    """Vector changes to mirror into the FAISS indexes after the transaction commits."""

    removed: VectorIds
    added: dict[EmbeddingKind, tuple[list[int], list[Vectors]]]
    # Per frame, in the order the detections were given.
    detection_ids: dict[int, list[int]]


def store_batch(
    session: Session,
    batch: BatchAnalysis,
    embedder: ModelIdentity,
    detector: ModelIdentity,
    completes_jobs: bool = True,
) -> IndexDelta:
    """Replace any earlier results for these frames.

    `completes_jobs` is off when more work follows once the last frame is stored.
    """
    wanted = [frame.task.frame_id for frame in batch.frames]
    # Media can be deleted while its frames are being analyzed.
    existing = set(session.scalars(select(Frame.id).where(Frame.id.in_(wanted))))
    frames = [frame for frame in batch.frames if frame.task.frame_id in existing]

    removed = vector_ids(session, Embedding.frame_id.in_(existing))
    session.execute(delete(Embedding).where(Embedding.frame_id.in_(existing)))
    session.execute(delete(Detection).where(Detection.frame_id.in_(existing)))

    detector_id = _model_id(session, ModelRole.DETECTOR, detector)
    embedder_id = _model_id(session, ModelRole.EMBEDDER, embedder)
    detections = {frame.task.frame_id: _detection_rows(frame, detector_id) for frame in frames}
    session.add_all([row for rows in detections.values() for row in rows])
    session.flush()

    embeddings: list[tuple[Embedding, Vectors]] = []
    for frame in frames:
        rows = detections[frame.task.frame_id]
        embeddings.append((_embedding_row(frame, embedder_id, frame.embedding), frame.embedding))
        embeddings += [
            (_embedding_row(frame, embedder_id, vector, rows[index].id), vector)
            for index, vector in frame.regions.items()
        ]
    session.add_all([row for row, _ in embeddings])
    session.flush()

    added: dict[EmbeddingKind, tuple[list[int], list[Vectors]]] = {}
    for row, vector in embeddings:
        ids, vectors = added.setdefault(row.kind, ([], []))
        ids.append(row.id)
        vectors.append(vector)

    _advance_jobs(session, frames, batch.timings_ms, completes_jobs)
    detection_ids = {frame_id: [row.id for row in rows] for frame_id, rows in detections.items()}
    return IndexDelta(removed, added, detection_ids)


def vector_ids(session: Session, condition: ColumnElement[bool]) -> VectorIds:
    grouped: VectorIds = defaultdict(list)
    for kind, vector_id in session.execute(select(Embedding.kind, Embedding.id).where(condition)):
        grouped[kind].append(vector_id)
    return dict(grouped)


def _detection_rows(frame: FrameAnalysis, model_id: int) -> list[Detection]:
    return [
        Detection(
            frame_id=frame.task.frame_id,
            media_id=frame.task.media_id,
            model_id=model_id,
            label=found.label,
            confidence=found.confidence,
            x1=found.x1,
            y1=found.y1,
            x2=found.x2,
            y2=found.y2,
            look=_look(frame, index),
        )
        for index, found in enumerate(frame.detections)
    ]


def _look(frame: FrameAnalysis, index: int) -> bytes | None:
    """The detector's own embedding tells things apart best; some detectors have none."""
    look = frame.detections[index].embedding
    if look is None:
        look = frame.regions.get(index)
    return None if look is None else look.astype(np.float32).tobytes()


def _embedding_row(
    frame: FrameAnalysis, model_id: int, vector: Vectors, detection_id: int | None = None
) -> Embedding:
    return Embedding(
        kind=EmbeddingKind.FRAME if detection_id is None else EmbeddingKind.REGION,
        model_id=model_id,
        media_id=frame.task.media_id,
        frame_id=frame.task.frame_id,
        detection_id=detection_id,
        vector=vector.astype(np.float32).tobytes(),
    )


def _advance_jobs(
    session: Session,
    frames: list[FrameAnalysis],
    timings_ms: dict[str, float],
    completes: bool,
) -> None:
    analyzed: dict[int, int] = defaultdict(int)
    for frame in frames:
        analyzed[frame.task.media_id] += 1
    for job in session.scalars(select(IndexJob).where(IndexJob.media_id.in_(analyzed))):
        count = analyzed[job.media_id]
        if job.frames_done:
            totals = dict(job.timings_ms)
        else:
            totals = {"prepare": job.timings_ms.get("prepare", 0.0)}
        for step, per_frame in timings_ms.items():
            totals[step] = round(totals.get(step, 0.0) + per_frame * count, 1)
        job.timings_ms = totals
        job.frames_done += count
        if completes and job.frames_done >= job.frames_total:
            job.status, job.finished_at, job.error = JobStatus.INDEXED, utcnow(), None


def _model_id(session: Session, role: ModelRole, identity: ModelIdentity) -> int:
    query = select(VisionModel.id).where(VisionModel.fingerprint == identity.fingerprint)
    found = session.scalar(query)
    if found is not None:
        return found
    model = VisionModel(
        role=role,
        key=identity.key,
        fingerprint=identity.fingerprint,
        dimension=identity.dimension,
    )
    session.add(model)
    session.flush()
    return model.id
