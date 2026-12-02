import importlib.util
from argparse import Namespace
from pathlib import Path

import pytest

from app.models import ExperimentRun, WeightSnapshot
from tests.factories import make_paper, make_query, uniform_scores

RUNNER = Path(__file__).resolve().parents[1] / "evaluation" / "run_experiment.py"


def load_runner():
    spec = importlib.util.spec_from_file_location("run_experiment", RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def add(db, paper, mode, cycle, score, phase="train", chunks=None, run="exp"):
    record = make_query(db, paper, mode=mode, scores=uniform_scores(score))
    record.experiment_run, record.cycle, record.phase = run, cycle, phase
    if chunks is not None:
        record.retrieved = [r for r in record.retrieved if r.chunk_id in chunks]
    db.commit()
    return record


@pytest.fixture
def experiment(db):
    paper = make_paper(db, chunk_texts=("a", "b", "c"))
    db.add(ExperimentRun(id="exp", config={"cycles": 2}))
    add(db, paper, "baseline", 0, 0.4)
    first = add(db, paper, "proposed", 0, 0.5, chunks={"2401.00001#0", "2401.00001#1"})
    db.add(WeightSnapshot(alpha=0.6, beta=0.25, gamma=0.15, trigger="evaluation", experiment_run="exp",
                          query_id=first.id))
    second = add(db, paper, "proposed", 1, 0.7, chunks={"2401.00001#0", "2401.00001#2"})
    db.add(WeightSnapshot(alpha=0.55, beta=0.3, gamma=0.15, trigger="evaluation", experiment_run="exp",
                          query_id=second.id))
    add(db, paper, "baseline", 2, 0.3, phase="test")
    add(db, paper, "proposed", 2, 0.6, phase="test")
    db.commit()
    return paper


def test_list_experiments(client, experiment):
    [run] = client.get("/api/experiments").json()
    assert run["experiment_run"] == "exp"
    assert (run["queries"], run["completed"], run["cycles"]) == (5, 5, 3)
    assert run["modes"] == ["baseline", "proposed"]
    assert run["config"] == {"cycles": 2}


def test_cycle_metrics(client, experiment):
    body = client.get("/api/experiments/exp/cycles").json()
    rows = {(c["cycle"], c["mode"], c["phase"]): c["means"]["overall"] for c in body["cycles"]}
    assert rows == {
        (0, "baseline", "train"): pytest.approx(0.4),
        (0, "proposed", "train"): pytest.approx(0.5),
        (1, "proposed", "train"): pytest.approx(0.7),
        (2, "baseline", "test"): pytest.approx(0.3),
        (2, "proposed", "test"): pytest.approx(0.6),
    }
    weights = [(w["cycle"], w["alpha"]) for w in body["weights"]]
    assert weights == [(-1, 0.7), (0, 0.6), (1, 0.55), (2, 0.55)]
    [change] = body["retrieval_change"]
    assert change["cycle"] == 1
    assert change["mean_topk_jaccard_vs_previous"] == pytest.approx(1 / 3)


def test_unknown_experiment(client):
    assert client.get("/api/experiments/nope/cycles").status_code == 404


def test_runner_plan():
    runner = load_runner()
    questions = [{"question": "q1", "paraphrase": "p1"}, {"question": "q2", "paraphrase": "p2"}]
    args = Namespace(cycles=2, baseline_cycles=1, test="paraphrase", test_limit=1)
    steps = runner.plan(args, questions)
    assert steps[:3] == [("q1", "baseline", 0, "train", False), ("q1", "proposed", 0, "train", True),
                         ("q2", "baseline", 0, "train", False)]
    assert ("q1", "baseline", 1, "train", False) not in steps
    assert steps[-2:] == [("p1", "baseline", 2, "test", False), ("p1", "proposed", 2, "test", False)]
    assert len(steps) == 8


def test_questions_file():
    import json

    questions = json.loads((RUNNER.parent / "questions.json").read_text())
    assert len(questions) >= 20
    assert all(q["question"] != q["paraphrase"] for q in questions)
    assert len({q["id"] for q in questions}) == len(questions)


def load_plotter():
    spec = importlib.util.spec_from_file_location("plot_results", RUNNER.parent / "plot_results.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plotter_builds_report_from_exported_files(client, experiment, settings, db, tmp_path, monkeypatch):
    runner = load_runner()
    folder = runner.export(db, settings, "exp", tmp_path)
    plotter = load_plotter()
    monkeypatch.setattr("sys.argv", ["plot_results.py", "exp", "--results", str(tmp_path)])
    plotter.main()
    for name in ("metrics_by_cycle.png", "weights.png", "retrieval_change.png", "latency.png", "report.md"):
        assert (folder / name).exists(), name
    report = (folder / "report.md").read_text(encoding="utf-8")
    assert "| 1 | train | baseline | 1 |" in report
    assert "| overall | 0.300 | 0.600 | +0.300 |" in report
    assert (folder / "test_comparison.png").exists()


@pytest.fixture
def scripted_run(settings):
    from datetime import datetime, timedelta, timezone

    from fastapi.testclient import TestClient

    from app.main import create_app
    from app.services.container import build_services
    from app.services.paper_retrieval import PaperRetriever
    from tests.fakes import FakeArxivClient, HashEmbedder, ScriptedLLM, arxiv_paper
    from tests.test_judges import judge

    now = datetime.now(timezone.utc)
    papers = [arxiv_paper(f"2501.0000{i}", f"Speculative decoding {i}", f"Speculative decoding drafts tokens {i}.",
                          now - timedelta(days=20 * i)) for i in range(1, 4)]
    writer = ScriptedLLM({"answer": "Speculative decoding drafts tokens [1].", "insufficient_evidence": False})
    learning, audit = ScriptedLLM(judge("relevant")), ScriptedLLM(judge("partial"))
    audit.model = "audit-llm"
    services = build_services(settings, embedder=HashEmbedder(), llm=writer, evaluator_llm=learning,
                              audit_llm=audit)
    services.retrieval.paper_retriever = PaperRetriever(settings, FakeArxivClient(papers))
    with TestClient(create_app(settings, services)) as client:
        with client.app.state.session_factory() as session:
            yield Namespace(services=services, session=session, learning=learning, audit=audit,
                            args=Namespace(run_id="exp", audit="test"))


def test_attempts_without_learning_scores_are_rerun(scripted_run):
    from app.services.llm import LLMError

    runner, run = load_runner(), scripted_run
    step = ("How does speculative decoding work?", "proposed", 0, "train", True)
    run.learning.responses = [LLMError("judge down"), run.learning.responses[0]]
    first = runner.run_step(run.session, run.services, run.args, step)
    assert first.status == "failed" and first.error.startswith("evaluation failed")
    assert runner.completed_record(run.session, "exp", *step[:4]) is None
    second = runner.run_step(run.session, run.services, run.args, step)
    assert second.status == "completed" and second.evaluation is not None
    assert runner.completed_record(run.session, "exp", *step[:4]).id == second.id


def test_missing_audits_are_backfilled_on_resume(scripted_run):
    from app.services.llm import LLMError

    runner, run = load_runner(), scripted_run
    step = ("How does speculative decoding work in practice?", "baseline", 3, "test", False)
    run.audit.responses = [LLMError("audit down"), run.audit.responses[0]]
    record = runner.run_step(run.session, run.services, run.args, step)
    assert record.status == "completed" and record.audit is None
    done = runner.completed_record(run.session, "exp", *step[:4])
    assert done.id == record.id and runner.wants_audit(run.services, run.args, "test")
    assert runner.backfill_audit(run.session, run.services, done)
    assert done.audit.evaluator_model == "audit-llm" and done.evaluation.evaluator_model == "scripted-llm"
    assert not runner.wants_audit(run.services, run.args, "train")


def test_unscored_legacy_rows_are_retired(db):
    runner = load_runner()
    paper = make_paper(db)
    unscored = make_query(db, paper)
    scored = make_query(db, paper, scores=uniform_scores(0.5))
    for record in (unscored, scored):
        record.experiment_run = "exp"
    db.commit()
    assert runner.retire_unscored(db, "exp") == 1
    db.refresh(unscored)
    db.refresh(scored)
    assert unscored.status == "failed" and unscored.error.startswith("evaluation failed")
    assert scored.status == "completed"


def test_resume_refuses_a_changed_protocol():
    runner = load_runner()
    stored = {"llm": "groq:writer", "cycles": 3, "git_commit": "aaa"}
    assert runner.protocol_mismatches(stored, {"llm": "groq:writer", "cycles": 3, "git_commit": "bbb"}) == []
    [problem] = runner.protocol_mismatches(stored, {"llm": "groq:other", "cycles": 3, "self_refine_max_retries": 1})
    assert problem.startswith("llm:")


def test_experiment_disables_self_refinement_unless_allowed(settings, monkeypatch):
    runner = load_runner()
    monkeypatch.setattr(runner, "get_settings", lambda: settings.model_copy(update={"self_refine_max_retries": 2}))
    assert runner.experiment_settings(runner.parse_args([])).self_refine_max_retries == 0
    allowed = runner.experiment_settings(runner.parse_args(["--allow-self-refine"]))
    assert allowed.self_refine_max_retries == 2


def test_export_is_utf8_and_includes_ranker_history(experiment, db, settings, tmp_path):
    import json

    from app.models import QueryRecord, RankerModel

    db.query(QueryRecord).first().text = "Why does α-decay matter — really?"
    db.add(RankerModel(experiment_run="exp", status="rejected", feature_names=[], coefficients=[], intercept=0.0,
                       feature_means=[], feature_scales=[], examples=60, queries=8, note="rejected: gain below 0.005",
                       metrics={"cv_ndcg": 0.8, "coefficients": {"semantic": 1.0}}))
    db.commit()
    folder = load_runner().export(db, settings, "exp", tmp_path)
    assert "α-decay matter —" in (folder / "queries.csv").read_text(encoding="utf-8")
    [model] = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["ranker_models"]
    assert model["status"] == "rejected" and model["metrics"] == {"cv_ndcg": 0.8}


def test_report_states_sample_size_ranker_status_and_recovered_failures(experiment, db, settings, tmp_path,
                                                                        monkeypatch):
    from app.models import RankerModel

    retried = make_query(db, experiment, mode="proposed", status="failed")
    retried.experiment_run, retried.cycle, retried.phase = "exp", 2, "test"
    retried.error = "evaluation failed: judge down"
    db.add(RankerModel(experiment_run="exp", status="rejected", feature_names=[], coefficients=[], intercept=0.0,
                       feature_means=[], feature_scales=[], examples=60, queries=8,
                       note="rejected: gain below 0.005", metrics={"cv_ndcg": 0.81, "incumbent_ndcg": 0.8}))
    db.commit()
    folder = load_runner().export(db, settings, "exp", tmp_path)
    monkeypatch.setattr("sys.argv", ["plot_results.py", "exp", "--results", str(tmp_path)])
    load_plotter().main()
    report = (folder / "report.md").read_text(encoding="utf-8")
    assert "n = 1 paired held-out questions" in report and "treat the result as indicative" in report
    assert "No model was promoted" in report and "| #" in report and "rejected: gain below 0.005" in report
    assert "**Failed attempts:** 1 (1 later succeeded on resume)" in report
    assert report.index("## Learned ranker") < report.index("## Mean learning-judge scores per cycle")
    assert "No audit judge was recorded for this run" in report
    assert report.index("## Limitations of the independent evaluation") < report.index("## Learned ranker")


def test_export_and_report_record_paper_search_sources(experiment, db, settings, tmp_path, monkeypatch):
    import json

    from app.models import ArxivSearchCache
    from app.services.paper_retrieval import search_cache_key

    db.add(ArxivSearchCache(key=search_cache_key(settings, "What is attention?"), search_query="q",
                            paper_ids=[], source="openalex+arxiv_oai"))
    db.commit()
    folder = load_runner().export(db, settings, "exp", tmp_path)
    sources = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["paper_sources"]
    assert sources == {"counts": {"openalex+arxiv_oai": 1}, "by_text": {"What is attention?": "openalex+arxiv_oai"}}
    monkeypatch.setattr("sys.argv", ["plot_results.py", "exp", "--results", str(tmp_path)])
    load_plotter().main()
    report = (folder / "report.md").read_text(encoding="utf-8")
    assert "## Paper retrieval sources" in report and "**openalex+arxiv_oai:** 1 of 1 question texts" in report
    assert "both systems saw an identical corpus" in report and "- `openalex+arxiv_oai`: What is attention?" in report


GROQ_URL = "https://api.groq.com/openai/v1"


def judge_config(evaluator, audit, settings):
    return {"evaluator": evaluator, "audit_judge": audit, "settings": settings}


def test_limitations_disclose_same_family_judges():
    text = "\n".join(load_plotter().limitations_section(judge_config(
        "openai_compatible:openai/gpt-oss-20b", "openai_compatible:openai/gpt-oss-120b",
        {"llm_provider": "openai_compatible", "llm_base_url": GROQ_URL},
    )))
    assert "## Limitations of the independent evaluation" in text
    assert "`openai/gpt-oss-20b` via `api.groq.com`" in text and "`openai/gpt-oss-120b` via `api.groq.com`" in text
    assert "distinct models from the same model family (`openai/gpt-oss`)" in text
    assert "reduces the strength of the audit's independence" in text and "does not invalidate" in text
    assert "does not by itself mean the models are related" in text
    assert "not a fully independent evaluator" in text
    assert "completely independent" not in text and "fully independent evaluator" not in text.replace("not a fully", "")


def test_limitations_for_different_family_judges_make_no_family_claim():
    text = "\n".join(load_plotter().limitations_section(judge_config(
        "openai_compatible:gemini-3.5-flash", "anthropic:claude-opus-5",
        {"llm_provider": "openai_compatible", "llm_base_url": GROQ_URL,
         "evaluator_base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
         "audit_provider": "anthropic"},
    )))
    assert "do not identify a shared model family" in text and "does not establish that the models are unrelated" in text
    assert "same model family" not in text and "same provider" not in text
    assert "`claude-opus-5` via `anthropic`" in text and "generativelanguage.googleapis.com" in text
    assert "not a fully independent evaluator" in text


def test_limitations_avoid_claims_without_metadata():
    plotter = load_plotter()
    no_audit = "\n".join(plotter.limitations_section({}))
    assert "No audit judge was recorded" in no_audit and "an unrecorded model" in no_audit
    assert "same model family" not in no_audit and "provider" not in no_audit
    unknown = "\n".join(plotter.limitations_section(judge_config(None, "openai_compatible:some-auditor", None)))
    assert "learning judge was not recorded" in unknown and "could not be determined" in unknown
    assert "same model family" not in unknown and "same provider" not in unknown and " via " not in unknown


def test_bootstrap_ci_brackets_the_mean():
    plotter = load_plotter()
    low, high = plotter.bootstrap_ci([0.1, 0.2, 0.3, 0.4, 0.5])
    assert low <= 0.3 <= high
    assert plotter.bootstrap_ci([]) is None
    assert plotter.bootstrap_ci([0.1, 0.2, 0.3, 0.4]) is None
