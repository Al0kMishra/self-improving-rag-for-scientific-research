import logging
import time
from typing import Literal

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models import Citation, QueryRecord, RetrievedChunk
from app.services.adaptation import WeightAdapter
from app.services.citations import map_citations
from app.services.evaluation import AuditJudge, SelfEvaluator
from app.services.generation import AnswerGenerator, EvidenceItem, GeneratedAnswer
from app.services.ranker import RankerTrainer
from app.services.ranking import ScoredChunk
from app.services.retrieval_pipeline import RetrievalOutcome, RetrievalPipeline

logger = logging.getLogger(__name__)

Mode = Literal["baseline", "proposed"]


def evidence_items(outcome: RetrievalOutcome, items: list[ScoredChunk], start: int) -> list[EvidenceItem]:
    evidence = []
    for number, item in enumerate(items, start=start):
        chunk = outcome.chunks[item.chunk_id]
        evidence.append(
            EvidenceItem(
                number=number,
                chunk_id=chunk.id,
                paper_id=chunk.paper_id,
                title=chunk.paper.title,
                year=chunk.paper.published_at.year,
                section=chunk.section,
                page=chunk.page,
                text=chunk.text,
            )
        )
    return evidence


def stored_evidence(record: QueryRecord) -> list[EvidenceItem]:
    shown = sorted((item for item in record.retrieved if not item.explored), key=lambda item: item.rank)
    return [
        EvidenceItem(
            number=number,
            chunk_id=item.chunk.id,
            paper_id=item.chunk.paper_id,
            title=item.chunk.paper.title,
            year=item.chunk.paper.published_at.year,
            section=item.chunk.section,
            page=item.chunk.page,
            text=item.chunk.text,
        )
        for number, item in enumerate(shown, start=1)
    ]


def build_evidence(outcome: RetrievalOutcome) -> list[EvidenceItem]:
    return evidence_items(outcome, outcome.selected, 1)


def build_extra_evidence(outcome: RetrievalOutcome) -> list[EvidenceItem]:
    return evidence_items(outcome, outcome.explored, len(outcome.selected) + 1)


class QueryPipeline:
    def __init__(
        self,
        settings: Settings,
        retrieval: RetrievalPipeline,
        generator: AnswerGenerator,
        evaluator: SelfEvaluator | None = None,
        adapter: WeightAdapter | None = None,
        trainer: RankerTrainer | None = None,
        auditor: AuditJudge | None = None,
    ):
        self.settings = settings
        self.retrieval = retrieval
        self.generator = generator
        self.evaluator = evaluator
        self.adapter = adapter
        self.trainer = trainer
        self.auditor = auditor

    def _store_retrieval(self, session: Session, record: QueryRecord, outcome: RetrievalOutcome) -> None:
        if record.retrieved:
            record.retrieved.clear()
            session.flush()
        record.keywords = outcome.arxiv.query.keywords
        record.search_query = outcome.arxiv.search_query
        record.embedding = outcome.query_vector
        record.alpha, record.beta, record.gamma = outcome.weights.alpha, outcome.weights.beta, outcome.weights.gamma
        record.retrieval_ms = outcome.timings_ms["total"]
        record.ranker_model_id = outcome.ranker_model_id
        rows = [(item, False, 1.0) for item in outcome.selected]
        rows += [(item, True, outcome.propensity) for item in outcome.explored]
        record.retrieved = [
            RetrievedChunk(
                chunk_id=item.chunk_id,
                rank=rank,
                similarity=item.similarity,
                semantic_score=item.semantic,
                recency_score=item.recency,
                feedback_score=item.feedback,
                final_score=item.final,
                features=item.features or None,
                explored=explored,
                propensity=propensity,
            )
            for rank, (item, explored, propensity) in enumerate(rows, start=1)
        ]

    def _evaluate(self, session: Session, record: QueryRecord, outcome: RetrievalOutcome, evidence) -> None:
        if self.evaluator is not None:
            self.evaluator(session, record, evidence, build_extra_evidence(outcome))

    def _apply_generated(
        self, record: QueryRecord, generated: GeneratedAnswer, evidence: list[EvidenceItem]
    ) -> None:
        mapped = map_citations(generated.answer, len(evidence))
        record.answer = mapped.answer
        record.insufficient_evidence = generated.insufficient_evidence
        record.missing_information = generated.missing_information
        record.invalid_citations = mapped.invalid_markers
        record.total_claims = len(mapped.claims)
        record.uncited_claims = len(mapped.uncited_claims)
        record.llm_model = self.generator.model
        by_number = {item.number: item for item in evidence}
        record.citations = [
            Citation(
                marker=link.marker,
                claim_index=link.claim_index,
                chunk_id=by_number[link.marker].chunk_id,
                claim=link.claim,
            )
            for link in mapped.links
        ]

    def _generate(self, record: QueryRecord, evidence: list[EvidenceItem]) -> None:
        started = time.perf_counter()
        generated = self.generator.generate(record.text, evidence)
        record.generation_ms = (time.perf_counter() - started) * 1000
        self._apply_generated(record, generated, evidence)

    def _critique_text(self, record: QueryRecord) -> str:
        parts = []
        if record.evaluation is not None:
            for key in ("groundedness", "citation_accuracy", "answer_relevance", "evidence_coverage"):
                value = record.evaluation.reasoning.get(key)
                if value:
                    parts.append(f"{key}: {value}")
        unsupported = [
            f"claim {c.claim_index + 1} [{c.marker}]: {c.verdict_reason}"
            for c in record.citations
            if c.support is not None and c.support < 1.0 and c.verdict_reason
        ]
        if unsupported:
            parts.append("unsupported citations: " + "; ".join(unsupported))
        if record.uncited_claims:
            parts.append(f"{record.uncited_claims} factual claims lacked citations")
        if record.invalid_citations:
            parts.append(f"invalid citation numbers used: {record.invalid_citations}")
        return "\n".join(parts)

    def _self_refine(
        self,
        session: Session,
        record: QueryRecord,
        outcome: RetrievalOutcome,
        evidence: list[EvidenceItem],
        max_results: int | None,
        recency_days: int | None,
        experiment_run: str | None,
    ) -> list[EvidenceItem]:
        if record.mode != "proposed" or self.settings.self_refine_max_retries <= 0:
            return evidence
        for _ in range(self.settings.self_refine_max_retries):
            low_coverage = (
                record.evaluation is not None
                and record.evaluation.evidence_coverage < self.settings.self_refine_min_coverage
            )
            if record.insufficient_evidence or low_coverage:
                gap_hint = record.missing_information or (
                    record.evaluation.reasoning.get("evidence_coverage") if record.evaluation else None
                )
                reformulated = self.generator.reformulate_query(record.text, gap_hint)
                if reformulated and reformulated.lower() != record.text.lower():
                    record.reformulated_text = reformulated
                    secondary = self.retrieval.run(
                        session,
                        reformulated,
                        record.mode,
                        max_results,
                        recency_days,
                        exclude_query_id=record.id,
                        experiment_run=experiment_run,
                    )
                    outcome = self.retrieval.merge(session, outcome, secondary)
                    self._store_retrieval(session, record, outcome)
                    evidence = build_evidence(outcome)
                    self._generate(record, evidence)
                    self._evaluate(session, record, outcome, evidence)
                    continue

            low_grounding = (
                record.evaluation is not None
                and record.evaluation.groundedness < self.settings.self_refine_min_groundedness
            )
            if low_grounding or record.uncited_claims > 0 or bool(record.invalid_citations):
                critique = self._critique_text(record)
                if not critique:
                    break
                started = time.perf_counter()
                revised = self.generator.revise(record.text, evidence, record.answer or "", critique)
                record.generation_ms = (record.generation_ms or 0.0) + (time.perf_counter() - started) * 1000
                self._apply_generated(record, revised, evidence)
                self._evaluate(session, record, outcome, evidence)
                continue
            break
        return evidence

    def run(
        self,
        session: Session,
        text: str,
        mode: Mode,
        experiment_run: str | None = None,
        cycle: int | None = None,
        max_results: int | None = None,
        recency_days: int | None = None,
        learn: bool = True,
        phase: str | None = None,
        audit: bool = False,
    ) -> QueryRecord:
        started = time.perf_counter()
        record = QueryRecord(
            text=text.strip(),
            mode=mode,
            status="pending",
            alpha=0.0,
            beta=0.0,
            gamma=0.0,
            experiment_run=experiment_run,
            cycle=cycle,
            phase=phase,
        )
        session.add(record)
        session.commit()
        explore = self.settings.exploration_per_query if mode == "proposed" and learn else 0
        try:
            outcome = self.retrieval.run(
                session, record.text, mode, max_results, recency_days,
                exclude_query_id=record.id, experiment_run=experiment_run, explore=explore,
            )
            self._store_retrieval(session, record, outcome)
            evidence = build_evidence(outcome)
            self._generate(record, evidence)
            record.status = "completed"
            record.total_ms = (time.perf_counter() - started) * 1000
            session.commit()
            self._evaluate(session, record, outcome, evidence)
            try:
                evidence = self._self_refine(
                    session, record, outcome, evidence, max_results, recency_days, experiment_run
                )
            except Exception as exc:
                logger.warning("self-refinement skipped for query %s: %s", record.id, exc)
                evidence = stored_evidence(record)
            if learn and self.adapter is not None:
                self.adapter.update(session, record, "evaluation")
            record.total_ms = (time.perf_counter() - started) * 1000
            session.commit()
            if learn and mode == "proposed" and self.trainer is not None:
                self.trainer.maybe_train(session, experiment_run)
            if audit and self.auditor is not None:
                started_audit = time.perf_counter()
                self.auditor(record, evidence)
                record.audit_ms = (time.perf_counter() - started_audit) * 1000
                session.commit()
        except Exception as exc:
            session.rollback()
            record = session.get(QueryRecord, record.id)
            record.status = "failed"
            record.error = f"{type(exc).__name__}: {exc}"[:2000]
            record.total_ms = (time.perf_counter() - started) * 1000
            session.commit()
            logger.exception("query %s failed", record.id)
        return record
