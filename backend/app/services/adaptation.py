import logging
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models import QueryRecord, WeightSnapshot
from app.services.weights import RankingWeights, current_weights, initial_weights

logger = logging.getLogger(__name__)

COMPONENTS = ("semantic", "recency", "feedback")
WEIGHT_ATTRS = {"semantic": "alpha", "recency": "beta", "feedback": "gamma"}


@dataclass
class LabelledChunk:
    semantic: float
    recency: float
    feedback: float
    relevance: float


@dataclass
class Update:
    before: RankingWeights
    after: RankingWeights
    slopes: dict[str, float]
    target: dict[str, float] | None
    learning_rate: float
    labels: int
    reason: str

    @property
    def changed(self) -> bool:
        return self.target is not None


def slope(values: list[float], labels: list[float]) -> float:
    n = len(values)
    mean_v, mean_l = sum(values) / n, sum(labels) / n
    variance = sum((l - mean_l) ** 2 for l in labels) / n
    if variance < 1e-12:
        return 0.0
    covariance = sum((v - mean_v) * (l - mean_l) for v, l in zip(values, labels)) / n
    return covariance / variance


def pairwise_margin(values: list[float], labels: list[float]) -> float:
    total_gap = 0.0
    weighted_diff = 0.0
    for i, label_i in enumerate(labels):
        for j, label_j in enumerate(labels):
            if label_i > label_j:
                gap = label_i - label_j
                total_gap += gap
                weighted_diff += (values[i] - values[j]) * gap
    if total_gap < 1e-12:
        return 0.0
    return weighted_diff / total_gap


def project_to_asymmetric_bounds(weights: list[float], lows: list[float], highs: list[float]) -> list[float]:
    def clipped(shift: float) -> list[float]:
        return [min(max(w - shift, low), high) for w, low, high in zip(weights, lows, highs)]

    lower = min(w - high for w, high in zip(weights, highs))
    upper = max(w - low for w, low in zip(weights, lows))
    for _ in range(100):
        shift = (lower + upper) / 2
        if sum(clipped(shift)) > 1.0:
            lower = shift
        else:
            upper = shift
    return clipped((lower + upper) / 2)


def project_to_bounds(weights: list[float], low: float, high: float) -> list[float]:
    return project_to_asymmetric_bounds(weights, [low] * len(weights), [high] * len(weights))


def compute_update(
    weights: RankingWeights,
    chunks: list[LabelledChunk],
    learning_rate: float,
    low: float,
    high: float,
    min_labels: int,
    alpha_min: float | None = None,
    prior: RankingWeights | None = None,
    prior_strength: float = 0.0,
) -> Update:
    slopes = {name: 0.0 for name in COMPONENTS}

    def unchanged(reason: str) -> Update:
        return Update(weights, weights, slopes, None, learning_rate, len(chunks), reason)

    if len(chunks) < min_labels:
        return unchanged(f"only {len(chunks)} labelled chunks, need {min_labels}")
    labels = [c.relevance for c in chunks]
    if max(labels) - min(labels) < 1e-9:
        return unchanged("all labelled chunks have the same relevance, no contrast to learn from")

    slopes = {name: slope([getattr(c, name) for c in chunks], labels) for name in COMPONENTS}
    margins = {name: pairwise_margin([getattr(c, name) for c in chunks], labels) for name in COMPONENTS}
    positive = {name: max(0.5 * slopes[name] + 0.5 * margins[name], 0.0) for name in COMPONENTS}
    total = sum(positive.values())
    if total < 1e-9:
        return unchanged("no component scored higher on relevant chunks")

    target = {name: value / total for name, value in positive.items()}
    if prior is not None and prior_strength > 0:
        target = {
            name: (1 - prior_strength) * target[name] + prior_strength * getattr(prior, WEIGHT_ATTRS[name])
            for name in COMPONENTS
        }
    effective_lr = learning_rate * min(1.0, len(chunks) / 8.0) if prior_strength > 0 else learning_rate
    current = [weights.alpha, weights.beta, weights.gamma]
    blended = [(1 - effective_lr) * w + effective_lr * target[name] for w, name in zip(current, COMPONENTS)]
    lows = [alpha_min if alpha_min is not None else low, low, low]
    alpha, beta, gamma = project_to_asymmetric_bounds(blended, lows, [high, high, high])
    return Update(
        weights, RankingWeights(alpha, beta, gamma), slopes, target, effective_lr, len(chunks),
        "moved toward the components that separate relevant from irrelevant evidence",
    )


def labelled_chunks(record: QueryRecord, overrides: dict[str, float] | None = None) -> list[LabelledChunk]:
    overrides = overrides or {}
    chunks = []
    for item in record.retrieved:
        relevance = overrides.get(item.chunk_id, item.judged_relevance)
        if relevance is None:
            continue
        chunks.append(LabelledChunk(item.semantic_score, item.recency_score, item.feedback_score, relevance))
    return chunks


class WeightAdapter:
    def __init__(self, settings: Settings):
        self.settings = settings

    def update(
        self,
        session: Session,
        record: QueryRecord,
        trigger: str,
        overrides: dict[str, float] | None = None,
        learning_rate: float | None = None,
    ) -> Update | None:
        if record.mode != "proposed" or record.status != "completed":
            return None
        weights = current_weights(session, self.settings, record.experiment_run)
        update = compute_update(
            weights,
            labelled_chunks(record, overrides),
            learning_rate or self.settings.weight_learning_rate,
            self.settings.weight_min,
            self.settings.weight_max,
            self.settings.adaptation_min_labels,
            alpha_min=self.settings.alpha_min,
            prior=initial_weights(self.settings),
            prior_strength=self.settings.weight_prior_strength,
        )
        if update.changed:
            session.add(
                WeightSnapshot(
                    alpha=update.after.alpha,
                    beta=update.after.beta,
                    gamma=update.after.gamma,
                    trigger=trigger,
                    experiment_run=record.experiment_run,
                    query_id=record.id,
                    signal=record.evaluation.retrieval_relevance if record.evaluation else None,
                    note=update.reason,
                    details={
                        "before": vars(update.before),
                        "slopes": update.slopes,
                        "target": update.target,
                        "learning_rate": update.learning_rate,
                        "labels": update.labels,
                    },
                )
            )
        logger.info("weight update after query %s (%s): %s", record.id, trigger, update.reason)
        return update

    def on_feedback(self, session: Session, record: QueryRecord, rating: int, chunk_id: str | None) -> Update | None:
        label = 1.0 if rating > 0 else 0.0
        if chunk_id is not None:
            overrides = {chunk_id: label}
        else:
            overrides = {citation.chunk_id: label for citation in record.citations}
        update = self.update(session, record, "feedback", overrides)
        session.commit()
        return update
