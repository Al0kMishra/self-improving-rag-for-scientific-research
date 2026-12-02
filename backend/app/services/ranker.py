import hashlib
import logging
import math
import random
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.database import utcnow
from app.models import Feedback, QueryRecord, RankerModel, RetrievedChunk
from app.services.features import FEATURE_NAMES, feature_vector
from app.services.feedback_scores import not_held_out
from app.services.weights import current_weights

logger = logging.getLogger(__name__)

Scorer = Callable[[dict[str, float]], float]
POSITIVE_LABEL = 0.75


@dataclass
class TrainingExample:
    query_id: int
    group: str
    features: dict[str, float]
    label: float
    weight: float
    explored: bool = False
    from_feedback: bool = False


@dataclass
class TrainingReport:
    trained: bool
    reason: str
    model: RankerModel | None = None
    examples: int = 0
    queries: int = 0
    metrics: dict = field(default_factory=dict)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def scope_filter(column, experiment_run: str | None):
    return column.is_(None) if experiment_run is None else column == experiment_run


def query_group(text: str) -> str:
    return " ".join(text.lower().split())


def model_score(model: RankerModel, features: dict[str, float]) -> float:
    values = feature_vector(features, model.feature_names)
    z = model.intercept + sum(
        coef * (value - mean) / scale
        for coef, value, mean, scale in zip(model.coefficients, values, model.feature_means, model.feature_scales)
    )
    return 1.0 / (1.0 + math.exp(-max(min(z, 35.0), -35.0)))


def active_model(session: Session, experiment_run: str | None) -> RankerModel | None:
    stmt = (
        select(RankerModel)
        .where(RankerModel.status == "active", scope_filter(RankerModel.experiment_run, experiment_run))
        .order_by(RankerModel.id.desc())
        .limit(1)
    )
    return session.scalars(stmt).first()


@dataclass
class LogisticFit:
    coefficients: list[float]
    intercept: float
    means: list[float]
    scales: list[float]

    def predict(self, rows: list[list[float]]) -> np.ndarray:
        x = (np.asarray(rows, dtype=float) - self.means) / self.scales
        return sigmoid(x @ np.asarray(self.coefficients) + self.intercept)


def fit_logistic(
    rows: list[list[float]], labels: list[float], weights: list[float], l2: float, iterations: int = 50
) -> LogisticFit:
    x = np.asarray(rows, dtype=float)
    y = np.asarray(labels, dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / w.mean()
    means = (w[:, None] * x).sum(axis=0) / w.sum()
    variance = (w[:, None] * (x - means) ** 2).sum(axis=0) / w.sum()
    scales = np.where(variance > 1e-12, np.sqrt(variance), 1.0)
    design = np.hstack([np.ones((len(x), 1)), (x - means) / scales])
    penalty = np.full(design.shape[1], l2)
    penalty[0] = 0.0
    beta = np.zeros(design.shape[1])
    for _ in range(iterations):
        p = sigmoid(design @ beta)
        gradient = design.T @ (w * (p - y)) + penalty * beta
        hessian = (design * (w * p * (1 - p))[:, None]).T @ design + np.diag(penalty + 1e-6)
        step = np.linalg.solve(hessian, gradient)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return LogisticFit(beta[1:].tolist(), float(beta[0]), means.tolist(), scales.tolist())


def ndcg_at_k(scores: list[float], labels: list[float], k: int) -> float | None:
    if max(labels) - min(labels) < 1e-9:
        return None
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
    ideal = sorted(labels, reverse=True)[:k]

    def dcg(gains: list[float]) -> float:
        return sum((2**g - 1) / math.log2(rank + 2) for rank, g in enumerate(gains))

    best = dcg(ideal)
    return dcg([labels[i] for i in order]) / best if best > 0 else None


def auc(scores: list[float], labels: list[float]) -> float | None:
    positives = [s for s, label in zip(scores, labels) if label >= POSITIVE_LABEL]
    negatives = [s for s, label in zip(scores, labels) if label < POSITIVE_LABEL]
    if not positives or not negatives:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def bootstrap_lower_bound(differences: list[float], confidence: float, samples: int = 2000) -> float | None:
    if len(differences) < 2:
        return None
    rng = random.Random(0)
    n = len(differences)
    means = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(samples))
    return means[int((1 - confidence) * samples)]


def grouped_folds(groups: list[str], folds: int) -> dict[str, int]:
    unique = sorted(set(groups), key=lambda g: hashlib.sha1(g.encode()).hexdigest())
    return {group: index % folds for index, group in enumerate(unique)}


class RankerTrainer:
    def __init__(self, settings: Settings):
        self.settings = settings

    def collect_examples(self, session: Session, experiment_run: str | None) -> list[TrainingExample]:
        rows = session.execute(
            select(RetrievedChunk, QueryRecord.text)
            .join(QueryRecord, QueryRecord.id == RetrievedChunk.query_id)
            .where(
                QueryRecord.mode == "proposed",
                QueryRecord.status == "completed",
                scope_filter(QueryRecord.experiment_run, experiment_run),
                not_held_out(),
                RetrievedChunk.features.is_not(None),
            )
            .order_by(RetrievedChunk.id)
        ).all()
        query_ids = {item.query_id for item, _ in rows}
        ratings: dict[tuple[int, str], int] = {}
        if query_ids:
            for feedback in session.scalars(
                select(Feedback)
                .where(Feedback.chunk_id.is_not(None), Feedback.query_id.in_(query_ids))
                .order_by(Feedback.id)
            ):
                ratings[(feedback.query_id, feedback.chunk_id)] = feedback.rating

        cap = self.settings.ranker_max_ips_weight
        examples = []
        for item, text in rows:
            rating = ratings.get((item.query_id, item.chunk_id))
            if rating is not None:
                label, weight, from_feedback = (1.0 if rating > 0 else 0.0), self.settings.ranker_feedback_weight, True
            elif item.judged_relevance is not None:
                label, weight, from_feedback = item.judged_relevance, 1.0, False
            else:
                continue
            propensity = item.propensity if item.propensity and item.propensity > 0 else 1.0
            examples.append(
                TrainingExample(
                    query_id=item.query_id,
                    group=query_group(text),
                    features=dict(item.features),
                    label=float(label),
                    weight=weight * min(1.0 / propensity, cap),
                    explored=bool(item.explored),
                    from_feedback=from_feedback,
                )
            )
        return examples

    def incumbent(self, session: Session, experiment_run: str | None) -> tuple[Scorer, str]:
        model = active_model(session, experiment_run)
        if model is not None:
            return (lambda features: model_score(model, features)), f"model #{model.id}"
        weights = current_weights(session, self.settings, experiment_run)
        return (
            lambda f: weights.alpha * f.get("semantic", 0) + weights.beta * f.get("recency", 0)
            + weights.gamma * f.get("feedback", 0.5)
        ), "heuristic"

    def _fit(self, examples: list[TrainingExample]) -> LogisticFit:
        return fit_logistic(
            [feature_vector(e.features) for e in examples],
            [e.label for e in examples],
            [e.weight for e in examples],
            self.settings.ranker_l2,
        )

    def cross_validate(self, examples: list[TrainingExample], incumbent: Scorer) -> dict:
        k = self.settings.retrieval_top_k
        folds = grouped_folds([e.group for e in examples], self.settings.ranker_cv_folds)
        candidate_scores: dict[int, float] = {}
        evaluated: list[TrainingExample] = []
        for fold in sorted(set(folds.values())):
            train = [e for e in examples if folds[e.group] != fold]
            held_out = [e for e in examples if folds[e.group] == fold]
            if not held_out or len({e.label for e in train}) < 2:
                continue
            fit = self._fit(train)
            for example, score in zip(held_out, fit.predict([feature_vector(e.features) for e in held_out])):
                candidate_scores[id(example)] = float(score)
            evaluated.extend(held_out)
        if not evaluated:
            return {}
        candidate_ndcg, queries = None, 0
        by_query: dict[int, list[TrainingExample]] = defaultdict(list)
        for example in evaluated:
            by_query[example.query_id].append(example)
        candidate_values, incumbent_values = [], []
        for items in by_query.values():
            labels = [e.label for e in items]
            candidate = ndcg_at_k([candidate_scores[id(e)] for e in items], labels, k)
            baseline = ndcg_at_k([incumbent(e.features) for e in items], labels, k)
            if candidate is not None and baseline is not None:
                candidate_values.append(candidate)
                incumbent_values.append(baseline)
        if candidate_values:
            candidate_ndcg = sum(candidate_values) / len(candidate_values)
            queries = len(candidate_values)
        predictions = [candidate_scores[id(e)] for e in evaluated]
        labels = [e.label for e in evaluated]
        logloss = -sum(
            y * math.log(max(p, 1e-9)) + (1 - y) * math.log(max(1 - p, 1e-9)) for p, y in zip(predictions, labels)
        ) / len(labels)
        differences = [c - b for c, b in zip(candidate_values, incumbent_values)]
        wins = sum(d > 1e-9 for d in differences)
        losses = sum(d < -1e-9 for d in differences)
        return {
            "cv_gain": sum(differences) / len(differences) if differences else None,
            "cv_gain_lower_bound": bootstrap_lower_bound(differences, self.settings.ranker_promotion_confidence),
            "promotion_confidence": self.settings.ranker_promotion_confidence,
            "cv_ndcg": candidate_ndcg,
            "incumbent_ndcg": sum(incumbent_values) / len(incumbent_values) if incumbent_values else None,
            "cv_auc": auc(predictions, labels),
            "cv_logloss": logloss,
            "cv_queries": queries,
            "cv_wins": wins,
            "cv_losses": losses,
        }

    def train(self, session: Session, experiment_run: str | None, force: bool = False) -> TrainingReport:
        examples = self.collect_examples(session, experiment_run)
        queries = len({e.query_id for e in examples})
        groups = len({e.group for e in examples})
        if len(examples) < self.settings.ranker_min_examples and not force:
            return TrainingReport(False, f"{len(examples)} labelled chunks, need {self.settings.ranker_min_examples}",
                                  examples=len(examples), queries=queries)
        if groups < self.settings.ranker_min_queries and not force:
            return TrainingReport(False, f"{groups} distinct questions, need {self.settings.ranker_min_queries}",
                                  examples=len(examples), queries=queries)
        if len({e.label for e in examples}) < 2:
            return TrainingReport(False, "all labels are equal, nothing to learn", examples=len(examples),
                                  queries=queries)

        incumbent, incumbent_name = self.incumbent(session, experiment_run)
        metrics = self.cross_validate(examples, incumbent)
        fit = self._fit(examples)
        metrics.update(
            {
                "incumbent": incumbent_name,
                "label_mean": sum(e.label for e in examples) / len(examples),
                "explored_examples": sum(e.explored for e in examples),
                "feedback_examples": sum(e.from_feedback for e in examples),
                "distinct_questions": groups,
                "coefficients": dict(zip(FEATURE_NAMES, fit.coefficients)),
            }
        )
        candidate, current = metrics.get("cv_ndcg"), metrics.get("incumbent_ndcg")
        gain, lower = metrics.get("cv_gain"), metrics.get("cv_gain_lower_bound")
        margin = self.settings.ranker_promotion_margin
        level = f"{self.settings.ranker_promotion_confidence:.0%}"
        if candidate is None or current is None or lower is None:
            promote, note = False, "rejected: not enough held-out questions with mixed labels to validate"
        elif gain < margin:
            promote = False
            note = f"rejected: cv nDCG {candidate:.3f} vs {incumbent_name} {current:.3f}, gain below {margin}"
        elif lower <= 0:
            promote = False
            note = (f"rejected: cv nDCG {candidate:.3f} vs {incumbent_name} {current:.3f}, gain not significant "
                    f"({level} lower bound {lower:+.3f})")
        else:
            promote = True
            note = (f"promoted: cv nDCG {candidate:.3f} vs {incumbent_name} {current:.3f} "
                    f"({level} lower bound on gain {lower:+.3f})")

        model = RankerModel(
            experiment_run=experiment_run,
            status="active" if promote else "rejected",
            feature_names=list(FEATURE_NAMES),
            coefficients=fit.coefficients,
            intercept=fit.intercept,
            feature_means=fit.means,
            feature_scales=fit.scales,
            examples=len(examples),
            queries=queries,
            metrics=metrics,
            note=note,
            activated_at=utcnow() if promote else None,
        )
        if promote:
            self._retire_active(session, experiment_run)
        session.add(model)
        session.commit()
        logger.info("ranker training (%s): %s", experiment_run or "live", note)
        return TrainingReport(promote, note, model, len(examples), queries, metrics)

    def maybe_train(self, session: Session, experiment_run: str | None) -> TrainingReport | None:
        if not self.settings.ranker_enabled:
            return None
        try:
            latest = session.scalars(
                select(RankerModel)
                .where(scope_filter(RankerModel.experiment_run, experiment_run))
                .order_by(RankerModel.id.desc())
                .limit(1)
            ).first()
            available = len(self.collect_examples(session, experiment_run))
            seen = latest.examples if latest is not None else 0
            if available < self.settings.ranker_min_examples or available - seen < self.settings.ranker_retrain_every:
                return None
            return self.train(session, experiment_run)
        except Exception as exc:
            session.rollback()
            logger.warning("ranker training failed: %s", exc)
            return None

    def _retire_active(self, session: Session, experiment_run: str | None) -> None:
        for model in session.scalars(
            select(RankerModel).where(
                RankerModel.status == "active", scope_filter(RankerModel.experiment_run, experiment_run)
            )
        ):
            model.status = "retired"

    def activate(self, session: Session, model: RankerModel) -> RankerModel:
        self._retire_active(session, model.experiment_run)
        model.status = "active"
        model.activated_at = utcnow()
        session.commit()
        return model

    def deactivate(self, session: Session, experiment_run: str | None) -> None:
        self._retire_active(session, experiment_run)
        session.commit()
