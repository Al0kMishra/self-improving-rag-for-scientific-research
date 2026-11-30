import math
import re
from dataclasses import dataclass, field
from datetime import datetime

from app.services.weights import RankingWeights

BASELINE_WEIGHTS = RankingWeights(alpha=1.0, beta=0.0, gamma=0.0)
RECENCY_INTENT_PATTERN = re.compile(
    r"\b(recent|recently|latest|newest|new|advances|current|currently|sota|state[- ]of[- ]the[- ]art|emerging|trend|trends|modern|202[4-9])\b",
    re.IGNORECASE,
)


@dataclass
class Candidate:
    chunk_id: str
    paper_id: str
    similarity: float
    published_at: datetime


@dataclass
class ScoredChunk:
    chunk_id: str
    paper_id: str
    similarity: float
    semantic: float
    recency: float
    feedback: float
    final: float
    features: dict[str, float] = field(default_factory=dict)
    learned: float | None = None


def recency_score(published_at: datetime, now: datetime, half_life_days: float) -> float:
    age_days = max(0.0, (now - published_at).total_seconds() / 86400)
    return math.pow(0.5, age_days / half_life_days)


def min_max(values: list[float]) -> list[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if high - low < 1e-9:
        return [1.0 for _ in values]
    return [(value - low) / (high - low) for value in values]


def calibrated_semantic(values: list[float], floor: float | None = None) -> list[float]:
    normalized = min_max(values)
    if floor is None or not values:
        return normalized
    span = 1.0 - floor
    rescaled = [min(max((v - floor) / span, 0.0), 1.0) for v in values]
    return [0.5 * norm + 0.5 * raw for norm, raw in zip(normalized, rescaled)]


def adapt_weights_for_query(
    weights: RankingWeights,
    query_text: str,
    alpha_min: float,
    weight_max: float,
) -> RankingWeights:
    if not RECENCY_INTENT_PATTERN.search(query_text):
        return weights
    delta = min(0.10, max(0.0, weights.alpha - alpha_min), max(0.0, weight_max - weights.beta))
    if delta <= 1e-9:
        return weights
    return RankingWeights(alpha=weights.alpha - delta, beta=weights.beta + delta, gamma=weights.gamma)


def score_candidates(
    candidates: list[Candidate],
    weights: RankingWeights,
    feedback: dict[str, float],
    now: datetime,
    half_life_days: float,
    semantic_calibration_floor: float | None = None,
) -> list[ScoredChunk]:
    semantic = calibrated_semantic([c.similarity for c in candidates], semantic_calibration_floor)
    scored = []
    for candidate, semantic_score in zip(candidates, semantic):
        recency = recency_score(candidate.published_at, now, half_life_days)
        feedback_score = feedback.get(candidate.chunk_id, 0.5)
        final = weights.alpha * semantic_score + weights.beta * recency + weights.gamma * feedback_score
        scored.append(
            ScoredChunk(
                chunk_id=candidate.chunk_id,
                paper_id=candidate.paper_id,
                similarity=candidate.similarity,
                semantic=semantic_score,
                recency=recency,
                feedback=feedback_score,
                final=final,
            )
        )
    return scored


def select_top(scored: list[ScoredChunk], top_k: int, max_per_paper: int) -> list[ScoredChunk]:
    ordered = sorted(scored, key=lambda s: (-s.final, -s.similarity, s.chunk_id))
    selected: list[ScoredChunk] = []
    per_paper: dict[str, int] = {}
    for item in ordered:
        if per_paper.get(item.paper_id, 0) >= max_per_paper:
            continue
        selected.append(item)
        per_paper[item.paper_id] = per_paper.get(item.paper_id, 0) + 1
        if len(selected) == top_k:
            break
    return selected
