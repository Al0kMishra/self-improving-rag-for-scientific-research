from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from app.core.config import Settings
from app.main import create_app
from app.models import QueryRecord
from app.services.container import build_services
from app.services.llm import LLMError
from app.services.paper_retrieval import PaperRetriever
from tests.factories import make_paper, make_query, uniform_scores
from tests.fakes import FakeArxivClient, HashEmbedder, ScriptedLLM, arxiv_paper

NOW = datetime.now(timezone.utc)
GROQ = "https://api.groq.com/openai/v1"
GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai"


def groq_writer(**overrides):
    return Settings(_env_file=None, llm_provider="openai_compatible", llm_base_url=GROQ, llm_model="writer",
                    llm_api_key="groq-key", **overrides)


def test_judge_on_another_service_never_receives_the_writer_key():
    with pytest.raises(ValidationError, match="EVALUATOR_API_KEY"):
        groq_writer(evaluator_base_url=GEMINI, evaluator_model="judge")
    configured = groq_writer(evaluator_base_url=GEMINI, evaluator_model="judge", evaluator_api_key="gemini-key")
    assert configured.evaluator_endpoint.api_key == "gemini-key"


def test_same_service_judge_inherits_the_key():
    configured = groq_writer(evaluator_model="judge")
    assert (configured.evaluator_endpoint.base_url, configured.evaluator_endpoint.api_key) == (GROQ, "groq-key")


def test_local_judge_needs_no_key():
    configured = groq_writer(evaluator_base_url="http://localhost:11434/v1", evaluator_model="qwen")
    assert configured.evaluator_endpoint.api_key is None
    assert configured.separate_evaluator


def test_audit_judge_is_optional():
    assert groq_writer().audit_endpoint is None


def test_audit_judge_inherits_from_the_learning_judge():
    configured = groq_writer(evaluator_base_url=GEMINI, evaluator_model="judge", evaluator_api_key="gemini-key",
                             audit_model="stronger-judge")
    audit = configured.audit_endpoint
    assert (audit.base_url, audit.model, audit.api_key) == (GEMINI, "stronger-judge", "gemini-key")


def test_audit_judge_must_differ_from_the_learning_judge():
    with pytest.raises(ValidationError, match="different model from the learning judge"):
        groq_writer(evaluator_model="judge", audit_model="judge")


def test_audit_judge_on_another_service_needs_its_own_key():
    with pytest.raises(ValidationError, match="AUDIT_API_KEY"):
        groq_writer(audit_base_url=GEMINI, audit_model="auditor")
    configured = groq_writer(audit_provider="anthropic", audit_model="claude-model",
                             audit_api_key=SecretStr("ant-key"))
    assert configured.audit_endpoint.label == "anthropic:claude-model"


def judge(relevance):
    def respond(prompt):
        return {
            "chunks": [{"evidence": n, "relevance": relevance, "reason": "r"} for n in range(1, 4)],
            "claims": [{"claim": 1, "factual": True,
                        "citations": [{"evidence": 1, "verdict": "supported", "reason": "ok"}]}],
            "aspects": [{"aspect": "mechanism", "covered": True}],
            "answer_relevance": 4,
            "answer_relevance_reason": "direct",
            "summary": "fine",
        }
    return respond


@pytest.fixture
def audited_client(settings):
    papers = [
        arxiv_paper(f"2501.0000{i}", f"Speculative decoding {i}", f"Speculative decoding drafts tokens {i}.",
                    NOW - timedelta(days=20 * i))
        for i in range(1, 4)
    ]
    llm = ScriptedLLM({"answer": "Speculative decoding drafts tokens [1].", "insufficient_evidence": False})
    learning_judge = ScriptedLLM(judge("relevant"))
    audit = ScriptedLLM(judge("irrelevant"))
    audit.model = "audit-llm"
    services = build_services(settings, embedder=HashEmbedder(), llm=llm, evaluator_llm=learning_judge,
                              audit_llm=audit)
    services.retrieval.paper_retriever = PaperRetriever(settings, FakeArxivClient(papers))
    with TestClient(create_app(settings, services)) as client:
        client.audit = audit
        yield client


def test_audit_scores_are_stored_separately_and_never_teach(audited_client):
    body = audited_client.post("/api/query", json={"query": "How does speculative decoding work?",
                                                   "audit": True}).json()
    assert body["status"] == "completed"
    assert body["evaluation"]["retrieval_precision"] == 1.0
    assert body["audit"]["retrieval_precision"] == 0.0
    assert body["audit"]["evaluator_model"] == "audit-llm"
    assert body["latency"]["audit_ms"] is not None
    assert all(r["judged_relevance"] == 1.0 for r in body["retrieved"])
    assert "Additional excerpts" not in audited_client.audit.prompts[-1][1]


def test_audit_runs_only_when_asked(audited_client):
    body = audited_client.post("/api/query", json={"query": "How does speculative decoding work?"}).json()
    assert body["audit"] is None and audited_client.audit.prompts == []


def test_audit_failure_keeps_the_answer(audited_client):
    audited_client.audit.responses = [LLMError("audit down")]
    body = audited_client.post("/api/query", json={"query": "How does speculative decoding work?",
                                                   "audit": True}).json()
    assert body["status"] == "completed" and body["evaluation"] is not None and body["audit"] is None


def test_audit_requires_a_configured_auditor(audited_client):
    audited_client.app.state.services.auditor = None
    response = audited_client.post("/api/query", json={"query": "How does speculative decoding work?",
                                                       "audit": True})
    assert response.status_code == 422 and "AUDIT_MODEL" in response.json()["detail"]


def test_status_shows_the_audit_judge(settings):
    configured = settings.model_copy(update={"llm_api_key": SecretStr("k"), "evaluator_model": "judge",
                                             "audit_model": "auditor"})
    with TestClient(create_app(configured, build_services(configured, embedder=HashEmbedder()))) as client:
        components = client.get("/api/system/status").json()["components"]
    assert components["audit_judge"] == {"status": "ok", "detail": "anthropic:auditor"}


def test_report_puts_the_audit_comparison_first(db, settings, tmp_path, monkeypatch):
    from app.models import AuditEvaluation
    from tests.test_experiments import load_plotter, load_runner

    paper = make_paper(db)
    for index in range(5):
        for mode, judge_score, audit_score in (("baseline", 0.5, 0.4), ("proposed", 0.7, 0.45)):
            record = make_query(db, paper, mode=mode, scores=uniform_scores(judge_score))
            record.text = f"held-out question {index}"
            record.experiment_run, record.cycle, record.phase = "exp", 0, "test"
            record.audit = AuditEvaluation(**uniform_scores(audit_score), overall=audit_score, reasoning={},
                                           evaluator_model="audit-llm")
    db.commit()
    folder = load_runner().export(db, settings, "exp", tmp_path)
    monkeypatch.setattr("sys.argv", ["plot_results.py", "exp", "--results", str(tmp_path)])
    load_plotter().main()
    report = (folder / "report.md").read_text(encoding="utf-8")
    audit_section = report.index("scored by the independent audit judge")
    judge_section = report.index("scored by the learning judge")
    assert audit_section < judge_section
    assert "| overall | 0.400 | 0.450 | +0.050 |" in report
    assert "| overall | 0.500 | 0.700 | +0.200 |" in report
    assert db.query(QueryRecord).count() == 10
