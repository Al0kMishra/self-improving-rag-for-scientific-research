from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.core.database import utcnow
from app.models import Chunk, Citation, Feedback, QueryRecord, RetrievedChunk

EXPLICIT_CHUNK_WEIGHT = 1.0
EXPLICIT_ANSWER_WEIGHT = 0.5
JUDGED_RELEVANCE_WEIGHT = 0.5
CITATION_SUPPORT_WEIGHT = 0.5


@dataclass
class Signal:
    chunk_id: str
    query_id: int
    value: float
    weight: float


def query_similarity(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def similarity_kernel(similarity: float, threshold: float) -> float:
    if similarity <= threshold:
        return 0.0
    return (similarity - threshold) / (1.0 - threshold)


def age_decay(created_at: datetime | None, now: datetime, half_life_days: float | None) -> float:
    if half_life_days is None or created_at is None:
        return 1.0
    age_days = max(0.0, (now - created_at).total_seconds() / 86400)
    return 0.5 ** (age_days / half_life_days)


HELD_OUT_PHASE = "test"


def not_held_out():
    return or_(QueryRecord.phase.is_(None), QueryRecord.phase != HELD_OUT_PHASE)


def learning_queries(session: Session, experiment_run: str | None) -> set[int]:
    scope = QueryRecord.experiment_run.is_(None) if experiment_run is None else (
        QueryRecord.experiment_run == experiment_run
    )
    stmt = select(QueryRecord.id).where(
        QueryRecord.mode == "proposed", QueryRecord.status == "completed", scope, not_held_out()
    )
    return set(session.scalars(stmt))


def collect_signals(
    session: Session,
    chunk_ids: list[str],
    exclude_query_id: int | None,
    experiment_run: str | None = None,
) -> list[Signal]:
    if not chunk_ids:
        return []
    signals: list[Signal] = []
    allowed = learning_queries(session, experiment_run) - {exclude_query_id}

    def keep(query_id: int) -> bool:
        return query_id in allowed

    for feedback in session.scalars(select(Feedback).where(Feedback.chunk_id.in_(chunk_ids))):
        if keep(feedback.query_id):
            signals.append(
                Signal(feedback.chunk_id, feedback.query_id, 1.0 if feedback.rating > 0 else 0.0, EXPLICIT_CHUNK_WEIGHT)
            )

    answer_feedback = session.execute(
        select(Feedback.query_id, Feedback.rating, Citation.chunk_id)
        .join(Citation, Citation.query_id == Feedback.query_id)
        .where(Feedback.chunk_id.is_(None), Citation.chunk_id.in_(chunk_ids))
    )
    for query_id, rating, chunk_id in answer_feedback:
        if keep(query_id):
            signals.append(Signal(chunk_id, query_id, 1.0 if rating > 0 else 0.0, EXPLICIT_ANSWER_WEIGHT))

    judged = session.execute(
        select(RetrievedChunk.query_id, RetrievedChunk.chunk_id, RetrievedChunk.judged_relevance).where(
            RetrievedChunk.chunk_id.in_(chunk_ids), RetrievedChunk.judged_relevance.is_not(None)
        )
    )
    for query_id, chunk_id, relevance in judged:
        if keep(query_id):
            signals.append(Signal(chunk_id, query_id, relevance, JUDGED_RELEVANCE_WEIGHT))

    supported = session.execute(
        select(Citation.query_id, Citation.chunk_id, Citation.support).where(
            Citation.chunk_id.in_(chunk_ids), Citation.support.is_not(None)
        )
    )
    for query_id, chunk_id, support in supported:
        if keep(query_id):
            signals.append(Signal(chunk_id, query_id, support, CITATION_SUPPORT_WEIGHT))
    return signals


def collect_paper_signals(
    session: Session,
    chunk_ids: list[str],
    allowed: set[int],
    paper_weight: float,
) -> list[Signal]:
    if not chunk_ids or paper_weight <= 0 or not allowed:
        return []
    chunk_papers = dict(session.execute(select(Chunk.id, Chunk.paper_id).where(Chunk.id.in_(chunk_ids))).tuples().all())
    paper_ids = set(chunk_papers.values())
    if not paper_ids:
        return []
    paper_to_chunks: dict[str, list[str]] = defaultdict(list)
    for cid, pid in chunk_papers.items():
        paper_to_chunks[pid].append(cid)
    excluded = set(chunk_ids)
    judged = session.execute(
        select(RetrievedChunk.query_id, Chunk.paper_id, RetrievedChunk.chunk_id, RetrievedChunk.judged_relevance)
        .join(Chunk, Chunk.id == RetrievedChunk.chunk_id)
        .where(Chunk.paper_id.in_(paper_ids), RetrievedChunk.judged_relevance.is_not(None))
    )
    signals: list[Signal] = []
    for query_id, paper_id, source_chunk_id, relevance in judged:
        if query_id not in allowed or source_chunk_id in excluded:
            continue
        for target_chunk_id in paper_to_chunks[paper_id]:
            signals.append(Signal(target_chunk_id, query_id, relevance, JUDGED_RELEVANCE_WEIGHT * paper_weight))
    return signals


def feedback_scores(
    session: Session,
    chunk_ids: list[str],
    query_vector: list[float] | None,
    prior_strength: float,
    similarity_threshold: float,
    exclude_query_id: int | None = None,
    experiment_run: str | None = None,
    paper_feedback_weight: float = 0.0,
    half_life_days: float | None = None,
    duplicate_similarity: float | None = None,
    now: datetime | None = None,
) -> dict[str, float]:
    signals = collect_signals(session, chunk_ids, exclude_query_id, experiment_run)
    if paper_feedback_weight > 0:
        allowed = learning_queries(session, experiment_run) - {exclude_query_id}
        signals.extend(collect_paper_signals(session, chunk_ids, allowed, paper_feedback_weight))
    query_ids = {s.query_id for s in signals}
    rows = session.execute(
        select(QueryRecord.id, QueryRecord.embedding, QueryRecord.created_at).where(QueryRecord.id.in_(query_ids))
    )
    now = now or utcnow()
    kernels = {}
    for query_id, embedding, created_at in rows:
        similarity = query_similarity(query_vector, embedding)
        if duplicate_similarity is not None and similarity >= duplicate_similarity:
            kernels[query_id] = 0.0
            continue
        kernels[query_id] = similarity_kernel(similarity, similarity_threshold) * age_decay(
            created_at, now, half_life_days
        )

    weighted_sum: dict[str, float] = defaultdict(float)
    total_weight: dict[str, float] = defaultdict(float)
    for signal in signals:
        weight = signal.weight * kernels.get(signal.query_id, 0.0)
        weighted_sum[signal.chunk_id] += weight * signal.value
        total_weight[signal.chunk_id] += weight

    return {
        chunk_id: (prior_strength * 0.5 + weighted_sum[chunk_id]) / (prior_strength + total_weight[chunk_id])
        for chunk_id in chunk_ids
    }
