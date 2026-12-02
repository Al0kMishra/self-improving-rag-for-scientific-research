import argparse
import csv
import json
import logging
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from sqlalchemy import select  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.core.database import create_db_engine, create_session_factory, utcnow  # noqa: E402
from app.models import Evaluation, ExperimentRun, QueryRecord, RankerModel, create_tables  # noqa: E402
from app.services.container import build_services  # noqa: E402
from app.services.experiments import experiment_cycles  # noqa: E402
from app.services.paper_retrieval import search_source  # noqa: E402
from app.services.query_pipeline import stored_evidence  # noqa: E402
from app.services.weights import ensure_initial_snapshot  # noqa: E402

logger = logging.getLogger("experiment")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Baseline vs Self-Improving RAG experiment.")
    parser.add_argument("--run-id", default=f"exp-{datetime.now():%Y%m%d-%H%M}")
    parser.add_argument("--questions", type=Path, default=ROOT / "evaluation" / "questions.json")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N questions")
    parser.add_argument("--cycles", type=int, default=3, help="feedback cycles for the proposed system")
    parser.add_argument("--baseline-cycles", type=int, default=1, help="cycles to measure the baseline in")
    parser.add_argument("--test", choices=["paraphrase", "none"], default="paraphrase")
    parser.add_argument("--test-limit", type=int, default=None, help="use only the first N paraphrases")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation" / "results")
    parser.add_argument(
        "--audit", choices=["test", "all", "none"], default="test",
        help="which phases the independent audit judge scores (needs AUDIT_MODEL)",
    )
    parser.add_argument(
        "--allow-self-refine", action="store_true",
        help="keep SELF_REFINE_MAX_RETRIES from .env; by default the controlled experiment disables self-refinement",
    )
    return parser.parse_args(argv)


SECRET_SETTINGS = {"llm_api_key", "evaluator_api_key", "audit_api_key"}
AUDIT_FIELDS = [
    f"audit_{name}" for name in (
        "retrieval_precision", "retrieval_relevance", "groundedness", "citation_accuracy",
        "answer_relevance", "evidence_coverage", "overall",
    )
]


def git_commit() -> str | None:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


PROTOCOL_KEYS = (
    "questions", "cycles", "baseline_cycles", "test", "test_limit", "llm", "evaluator", "audit_judge",
    "audit_phases", "embedding_model", "top_k", "initial_weights", "weight_bounds", "learning_rate",
    "exploration_per_query", "ranker_enabled", "self_refine_max_retries",
)
UNSCORED_ERROR = "evaluation failed: the learning judge produced no scores, so this attempt is rerun on resume"


def experiment_settings(args):
    update = {"arxiv_cache_ttl_hours": 24 * 365}
    if not args.allow_self_refine:
        update["self_refine_max_retries"] = 0
    return get_settings().model_copy(update=update)


def run_config(args, settings, questions) -> dict:
    return {
        "questions": len(questions),
        "cycles": args.cycles,
        "baseline_cycles": args.baseline_cycles,
        "test": args.test,
        "test_limit": args.test_limit,
        "llm": settings.generator_endpoint.label,
        "evaluator": settings.evaluator_endpoint.label,
        "audit_judge": settings.audit_endpoint.label if settings.audit_endpoint else None,
        "audit_phases": args.audit if settings.audit_endpoint else "none",
        "embedding_model": settings.embedding_model,
        "top_k": settings.retrieval_top_k,
        "initial_weights": [settings.alpha_init, settings.beta_init, settings.gamma_init],
        "weight_bounds": [settings.weight_min, settings.weight_max],
        "learning_rate": settings.weight_learning_rate,
        "exploration_per_query": settings.exploration_per_query,
        "ranker_enabled": settings.ranker_enabled,
        "self_refine_max_retries": settings.self_refine_max_retries,
        "git_commit": git_commit(),
        "settings": settings.model_dump(mode="json", exclude=SECRET_SETTINGS),
    }


def protocol_mismatches(stored: dict, current: dict) -> list[str]:
    return [
        f"{key}: run has {stored[key]!r}, current settings give {current.get(key)!r}"
        for key in PROTOCOL_KEYS
        if key in stored and stored[key] != current.get(key)
    ]


def completed_record(session, run, text, mode, cycle, phase) -> QueryRecord | None:
    stmt = (
        select(QueryRecord)
        .join(Evaluation, Evaluation.query_id == QueryRecord.id)
        .where(
            QueryRecord.experiment_run == run,
            QueryRecord.text == text,
            QueryRecord.mode == mode,
            QueryRecord.cycle == cycle,
            QueryRecord.phase == phase,
            QueryRecord.status == "completed",
        )
        .order_by(QueryRecord.id.desc())
    )
    return session.scalars(stmt.limit(1)).first()


def mark_unscored(record: QueryRecord) -> None:
    record.status = "failed"
    detail = record.error if record.error and record.error.startswith("evaluation failed") else UNSCORED_ERROR
    record.error = detail


def retire_unscored(session, run) -> int:
    records = session.scalars(
        select(QueryRecord)
        .outerjoin(Evaluation, Evaluation.query_id == QueryRecord.id)
        .where(QueryRecord.experiment_run == run, QueryRecord.status == "completed", Evaluation.id.is_(None))
    ).all()
    for record in records:
        mark_unscored(record)
    session.commit()
    return len(records)


def wants_audit(services, args, phase: str) -> bool:
    return services.auditor is not None and (args.audit == "all" or (args.audit == "test" and phase == "test"))


def backfill_audit(session, services, record: QueryRecord) -> bool:
    started = time.perf_counter()
    services.auditor(record, stored_evidence(record))
    record.audit_ms = (time.perf_counter() - started) * 1000
    session.commit()
    return record.audit is not None


def run_step(session, services, args, step) -> QueryRecord:
    text, mode, cycle, phase, learn = step
    record = services.query_pipeline.run(
        session, text, mode, experiment_run=args.run_id, cycle=cycle, learn=learn, phase=phase,
        audit=wants_audit(services, args, phase),
    )
    if record.status == "completed" and record.evaluation is None:
        mark_unscored(record)
        session.commit()
    return record


def paper_sources(session, settings, records) -> dict:
    by_text = {}
    for record in records:
        if record.text not in by_text:
            by_text[record.text] = search_source(session, settings, record.text) or "unknown"
    counts: dict[str, int] = {}
    for source in by_text.values():
        counts[source] = counts.get(source, 0) + 1
    return {"counts": counts, "by_text": by_text}


def ranker_history(session, run) -> list[dict]:
    models = session.scalars(
        select(RankerModel).where(RankerModel.experiment_run == run).order_by(RankerModel.id)
    ).all()
    return [
        {
            "id": model.id,
            "status": model.status,
            "created_at": model.created_at.isoformat() if model.created_at else None,
            "activated_at": model.activated_at.isoformat() if model.activated_at else None,
            "examples": model.examples,
            "queries": model.queries,
            "note": model.note,
            "metrics": {key: value for key, value in (model.metrics or {}).items() if key != "coefficients"},
        }
        for model in models
    ]


def plan(args, questions) -> list[tuple[str, str, int, str, bool]]:
    steps = []
    for cycle in range(args.cycles):
        for question in questions:
            if cycle < args.baseline_cycles:
                steps.append((question["question"], "baseline", cycle, "train", False))
            steps.append((question["question"], "proposed", cycle, "train", True))
    if args.test == "paraphrase":
        test_cycle = args.cycles
        for question in questions[: args.test_limit]:
            for mode in ("baseline", "proposed"):
                steps.append((question["paraphrase"], mode, test_cycle, "test", False))
    return steps


def warm_up(session, services, texts) -> None:
    for index, text in enumerate(texts, start=1):
        started = time.perf_counter()
        services.retrieval.run(session, text, "baseline")
        logger.info("warm-up %d/%d in %.0fs: %s", index, len(texts), time.perf_counter() - started, text)


def export(session, settings, run, output: Path) -> Path:
    folder = output / run
    folder.mkdir(parents=True, exist_ok=True)
    records = session.scalars(
        select(QueryRecord).where(QueryRecord.experiment_run == run).order_by(QueryRecord.id)
    ).all()
    fields = [
        "id", "phase", "cycle", "mode", "status", "text", "alpha", "beta", "gamma",
        "retrieval_precision", "retrieval_relevance", "groundedness", "citation_accuracy",
        "answer_relevance", "evidence_coverage", "overall",
        "retrieval_ms", "generation_ms", "evaluation_ms", "total_ms", "citations", "invalid_citations", "error",
        *AUDIT_FIELDS, "audit_ms",
    ]
    with (folder / "queries.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            evaluation = record.evaluation
            row = {name: getattr(record, name, None) for name in fields}
            for name in fields[9:16]:
                row[name] = getattr(evaluation, name) if evaluation else None
            for name in AUDIT_FIELDS:
                row[name] = getattr(record.audit, name.removeprefix("audit_")) if record.audit else None
            row["citations"] = len(record.citations)
            row["invalid_citations"] = len(record.invalid_citations or [])
            writer.writerow(row)
    summary = experiment_cycles(session, settings, run).model_dump(mode="json")
    run_row = session.get(ExperimentRun, run)
    summary["config"] = run_row.config if run_row else {}
    summary["ranker_models"] = ranker_history(session, run)
    summary["paper_sources"] = paper_sources(session, settings, records)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return folder


def open_run(session, args, settings, questions) -> ExperimentRun:
    current = run_config(args, settings, questions)
    run = session.get(ExperimentRun, args.run_id)
    if run is None:
        run = ExperimentRun(id=args.run_id, config=current)
        session.add(run)
        session.commit()
        return run
    mismatches = protocol_mismatches(run.config or {}, current)
    if mismatches:
        sys.exit(
            f"Run {args.run_id} was started with a different protocol or models, so resuming would mix "
            "configurations in one result set:\n  " + "\n  ".join(mismatches)
            + "\nRestore the original settings or start a new --run-id."
        )
    commits = run.config.get("resumed_commits", [run.config.get("git_commit")])
    if current["git_commit"] not in commits:
        logger.warning("resuming %s on a different git commit (%s)", args.run_id, current["git_commit"])
        run.config = {**run.config, "resumed_commits": [*commits, current["git_commit"]]}
        session.commit()
    return run


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = experiment_settings(args)
    settings.ensure_dirs()
    services = build_services(settings)
    if services.query_pipeline is None:
        sys.exit("No LLM configured. Set LLM_API_KEY (anthropic) or LLM_PROVIDER/LLM_BASE_URL in .env.")

    questions = json.loads(args.questions.read_text(encoding="utf-8"))[: args.limit]
    engine = create_db_engine(settings.database_url)
    create_tables(engine)
    sessions = create_session_factory(engine)

    with sessions() as session:
        run = open_run(session, args, settings, questions)
        ensure_initial_snapshot(session, settings, args.run_id)
        retired = retire_unscored(session, args.run_id)
        if retired:
            logger.info("%d earlier attempts had no learning-judge scores and will be rerun", retired)

        steps = plan(args, questions)
        texts = list(dict.fromkeys(step[0] for step in steps))
        warm_up(session, services, texts)

        started = time.perf_counter()
        for index, step in enumerate(steps, start=1):
            text, mode, cycle, phase, learn = step
            done = completed_record(session, args.run_id, text, mode, cycle, phase)
            if done is not None:
                if wants_audit(services, args, phase) and done.audit is None:
                    audited = backfill_audit(session, services, done)
                    logger.info("[%d/%d] backfilled audit for query %s: %s", index, len(steps), done.id,
                                "ok" if audited else "still failing")
                continue
            record = run_step(session, services, args, step)
            overall = record.evaluation.overall if record.evaluation else None
            audited = record.audit.overall if record.audit else None
            logger.info(
                "[%d/%d] %s cycle %d %s: %s overall=%s audit=%s in %.0fs (elapsed %.0f min)",
                index, len(steps), phase, cycle, mode, record.status,
                f"{overall:.3f}" if overall is not None else "n/a",
                f"{audited:.3f}" if audited is not None else "n/a",
                (record.total_ms or 0) / 1000, (time.perf_counter() - started) / 60,
            )

        missing = [step for step in steps if completed_record(session, args.run_id, *step[:4]) is None]
        run.status = "incomplete" if missing else "finished"
        run.finished_at = None if missing else utcnow()
        session.commit()
        folder = export(session, settings, args.run_id, args.output)
        logger.info("results written to %s", folder)
        if missing:
            logger.warning("%d of %d steps have no scored result yet; rerun the same command to resume",
                           len(missing), len(steps))


if __name__ == "__main__":
    main()
