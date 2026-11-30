import random
import time
from dataclasses import dataclass, field
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings
from app.core.database import utcnow
from app.models import Chunk
from app.services.document_processor import DocumentProcessor, ProcessingReport
from app.services.embeddings import Embedder
from app.services.features import chunk_features
from app.services.feedback_scores import feedback_scores
from app.services.indexer import Indexer
from app.services.paper_retrieval import PaperRetriever, RetrievalResult
from app.services.ranker import active_model, model_score
from app.services.ranking import (
    BASELINE_WEIGHTS,
    RECENCY_INTENT_PATTERN,
    Candidate,
    ScoredChunk,
    adapt_weights_for_query,
    score_candidates,
    select_top,
)
from app.services.vector_store import VectorStore
from app.services.weights import RankingWeights, current_weights

Mode = Literal["baseline", "proposed"]


@dataclass
class RetrievalOutcome:
    mode: Mode
    arxiv: RetrievalResult
    processing: ProcessingReport
    query_vector: list[float]
    weights: RankingWeights
    candidates: list[ScoredChunk]
    selected: list[ScoredChunk]
    chunks: dict[str, Chunk]
    timings_ms: dict[str, float] = field(default_factory=dict)
    explored: list[ScoredChunk] = field(default_factory=list)
    propensity: float = 1.0
    ranker_model_id: int | None = None
    text: str = ""
    experiment_run: str | None = None
    exclude_query_id: int | None = None
    explore: int = 0


@dataclass
class Ranked:
    weights: RankingWeights
    candidates: list[ScoredChunk]
    selected: list[ScoredChunk]
    explored: list[ScoredChunk]
    propensity: float
    ranker_model_id: int | None


class RetrievalPipeline:
    def __init__(
        self,
        settings: Settings,
        paper_retriever: PaperRetriever,
        document_processor: DocumentProcessor,
        indexer: Indexer,
        vector_store: VectorStore,
        embedder: Embedder,
    ):
        self.settings = settings
        self.paper_retriever = paper_retriever
        self.document_processor = document_processor
        self.indexer = indexer
        self.vector_store = vector_store
        self.embedder = embedder

    def _load_chunks(self, session: Session, chunk_ids: list[str]) -> dict[str, Chunk]:
        if not chunk_ids:
            return {}
        stmt = select(Chunk).options(selectinload(Chunk.paper)).where(Chunk.id.in_(chunk_ids))
        return {c.id: c for c in session.scalars(stmt) if not c.superseded}

    def _explore(self, ranked: list[ScoredChunk], selected: list[ScoredChunk], count: int, key: str):
        chosen = {item.chunk_id for item in selected}
        tail = [item for item in ranked if item.chunk_id not in chosen]
        if count <= 0 or not tail:
            return [], 1.0
        picks = random.Random(f"{self.settings.exploration_seed}:{key}").sample(tail, min(count, len(tail)))
        return picks, len(picks) / len(tail)

    def _rank(
        self,
        session: Session,
        text: str,
        mode: Mode,
        keywords: list[str],
        query_vector: list[float],
        candidates: list[Candidate],
        chunks: dict[str, Chunk],
        exclude_query_id: int | None,
        experiment_run: str | None,
        explore: int,
    ) -> Ranked:
        proposed = mode == "proposed"
        feedback = feedback_scores(
            session,
            [c.chunk_id for c in candidates],
            query_vector,
            self.settings.feedback_prior_strength,
            self.settings.feedback_similarity_threshold,
            exclude_query_id,
            experiment_run,
            paper_feedback_weight=self.settings.paper_feedback_weight if proposed else 0.0,
            half_life_days=self.settings.feedback_half_life_days,
            duplicate_similarity=self.settings.experiment_duplicate_similarity if experiment_run else None,
        )
        if proposed:
            base_weights = current_weights(session, self.settings, experiment_run)
            weights = adapt_weights_for_query(base_weights, text, self.settings.alpha_min, self.settings.weight_max)
            calibration_floor = self.settings.semantic_calibration_floor
        else:
            weights = BASELINE_WEIGHTS
            calibration_floor = None
        scored = score_candidates(
            candidates,
            weights,
            feedback,
            utcnow(),
            self.settings.recency_half_life_days,
            semantic_calibration_floor=calibration_floor,
        )
        recency_intent = bool(RECENCY_INTENT_PATTERN.search(text))
        for item in scored:
            chunk = chunks[item.chunk_id]
            item.features = chunk_features(
                semantic=item.semantic,
                similarity=item.similarity,
                recency=item.recency,
                feedback=item.feedback,
                keywords=keywords,
                text=chunk.text,
                title=chunk.paper.title,
                section=chunk.section,
                source=chunk.source,
                recency_intent=recency_intent,
            )
        model = active_model(session, experiment_run) if proposed and self.settings.ranker_enabled else None
        if model is not None:
            for item in scored:
                item.learned = model_score(model, item.features)
                item.final = item.learned
        selected = select_top(scored, self.settings.retrieval_top_k, self.settings.max_chunks_per_paper)
        ordered = sorted(scored, key=lambda s: (-s.final, -s.similarity, s.chunk_id))
        explored, propensity = self._explore(ordered, selected, explore, f"{exclude_query_id}:{text}")
        return Ranked(weights, scored, selected, explored, propensity, model.id if model is not None else None)

    def run(
        self,
        session: Session,
        text: str,
        mode: Mode,
        max_results: int | None = None,
        recency_days: int | None = None,
        exclude_query_id: int | None = None,
        experiment_run: str | None = None,
        explore: int = 0,
    ) -> RetrievalOutcome:
        timings: dict[str, float] = {}

        def timed(name, func, *args, **kwargs):
            started = time.perf_counter()
            result = func(*args, **kwargs)
            timings[name] = (time.perf_counter() - started) * 1000
            return result

        arxiv = timed("arxiv", self.paper_retriever.retrieve, session, text, max_results, recency_days)
        processing = timed("processing", self.document_processor.process_papers, session, arxiv.papers)
        timed("indexing", self.indexer.index_papers, session, arxiv.papers)
        [query_vector] = timed("query_embedding", self.embedder.embed, [text])
        hits = timed(
            "vector_search",
            self.vector_store.search_vector,
            query_vector,
            self.settings.retrieval_candidate_pool,
            [paper.id for paper in arxiv.papers],
        )

        started = time.perf_counter()
        chunks = self._load_chunks(session, [hit.chunk_id for hit in hits])
        candidates = [
            Candidate(hit.chunk_id, hit.paper_id, hit.similarity, chunks[hit.chunk_id].paper.published_at)
            for hit in hits
            if hit.chunk_id in chunks
        ]
        ranked = self._rank(
            session, text, mode, arxiv.query.keywords, query_vector, candidates, chunks,
            exclude_query_id, experiment_run, explore,
        )
        timings["ranking"] = (time.perf_counter() - started) * 1000
        timings["total"] = sum(timings.values())

        return RetrievalOutcome(
            mode=mode,
            arxiv=arxiv,
            processing=processing,
            query_vector=query_vector,
            weights=ranked.weights,
            candidates=ranked.candidates,
            selected=ranked.selected,
            chunks=chunks,
            timings_ms=timings,
            explored=ranked.explored,
            propensity=ranked.propensity,
            ranker_model_id=ranked.ranker_model_id,
            text=text,
            experiment_run=experiment_run,
            exclude_query_id=exclude_query_id,
            explore=explore,
        )

    def merge(self, session: Session, primary: RetrievalOutcome, secondary: RetrievalOutcome) -> RetrievalOutcome:
        started = time.perf_counter()
        chunks = {**secondary.chunks, **primary.chunks}
        fallback = {item.chunk_id: item.similarity for item in secondary.candidates}
        fallback.update({item.chunk_id: item.similarity for item in primary.candidates})
        ids = list(dict.fromkeys([*fallback]))
        similarities = self.vector_store.similarities(primary.query_vector, ids)
        candidates = [
            Candidate(cid, chunks[cid].paper_id, similarities.get(cid, fallback[cid]), chunks[cid].paper.published_at)
            for cid in ids
            if cid in chunks
        ]
        candidates.sort(key=lambda c: -c.similarity)
        candidates = candidates[: self.settings.retrieval_candidate_pool * 2]
        ranked = self._rank(
            session, primary.text, primary.mode, primary.arxiv.query.keywords, primary.query_vector,
            candidates, chunks, primary.exclude_query_id, primary.experiment_run, primary.explore,
        )
        timings = {
            key: primary.timings_ms.get(key, 0.0) + secondary.timings_ms.get(key, 0.0)
            for key in set(primary.timings_ms) | set(secondary.timings_ms)
        }
        timings["ranking"] = timings.get("ranking", 0.0) + (time.perf_counter() - started) * 1000
        return RetrievalOutcome(
            mode=primary.mode,
            arxiv=primary.arxiv,
            processing=primary.processing,
            query_vector=primary.query_vector,
            weights=ranked.weights,
            candidates=ranked.candidates,
            selected=ranked.selected,
            chunks=chunks,
            timings_ms=timings,
            explored=ranked.explored,
            propensity=ranked.propensity,
            ranker_model_id=ranked.ranker_model_id,
            text=primary.text,
            experiment_run=primary.experiment_run,
            exclude_query_id=primary.exclude_query_id,
            explore=primary.explore,
        )
