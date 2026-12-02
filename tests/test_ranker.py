import random
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.models import QueryRecord, RankerModel, RetrievedChunk
from app.services.container import build_services
from app.services.features import FEATURE_NAMES, chunk_features, section_kind
from app.services.feedback_scores import feedback_scores
from app.services.paper_retrieval import PaperRetriever
from app.services.ranker import (
    RankerTrainer,
    active_model,
    auc,
    fit_logistic,
    grouped_folds,
    model_score,
    ndcg_at_k,
)
from tests.factories import make_paper
from tests.fakes import FakeArxivClient, HashEmbedder, ScriptedLLM, arxiv_paper

NOW = datetime.now(timezone.utc)


def features(semantic=0.5, overlap=0.0, **extra):
    base = {name: 0.0 for name in FEATURE_NAMES}
    base.update({"semantic": semantic, "similarity": semantic, "recency": 0.5, "feedback": 0.5,
                 "lexical_overlap": overlap})
    base.update(extra)
    return base


def seed_training_data(db, questions=16, per_query=8, informative=True, experiment_run=None, seed=1):
    rng = random.Random(seed)
    paper = make_paper(db, "2501.09999", tuple(f"chunk text {i}" for i in range(per_query)))
    for q in range(questions):
        record = QueryRecord(text=f"question number {q} about topic {q}", mode="proposed", status="completed",
                             alpha=0.7, beta=0.15, gamma=0.15, experiment_run=experiment_run)
        rows = []
        for rank, chunk in enumerate(paper.chunks, start=1):
            relevant = rank % 2 == 0
            label = 1.0 if relevant else 0.0
            overlap = (0.9 if relevant else 0.1) if informative else rng.random()
            if not informative:
                label = float(rng.random() < 0.5)
            semantic = rng.random()
            rows.append(RetrievedChunk(
                chunk_id=chunk.id, rank=rank, similarity=semantic, semantic_score=semantic, recency_score=0.5,
                feedback_score=0.5, final_score=semantic, judged_relevance=label,
                features=features(semantic, overlap),
            ))
        record.retrieved = rows
        db.add(record)
    db.commit()


def test_fit_logistic_learns_the_informative_feature():
    rng = random.Random(3)
    rows, labels = [], []
    for _ in range(200):
        signal, noise = rng.random(), rng.random()
        rows.append([signal, noise])
        labels.append(1.0 if signal > 0.5 else 0.0)
    fit = fit_logistic(rows, labels, [1.0] * len(rows), l2=0.1)
    assert fit.coefficients[0] > 2 and abs(fit.coefficients[1]) < 1
    predictions = fit.predict([[0.9, 0.5], [0.1, 0.5]])
    assert predictions[0] > 0.8 > 0.2 > predictions[1]


def test_ranking_metrics():
    assert ndcg_at_k([0.9, 0.1], [1.0, 0.0], 2) == pytest.approx(1.0)
    assert ndcg_at_k([0.1, 0.9], [1.0, 0.0], 2) < 1.0
    assert ndcg_at_k([0.3, 0.4], [1.0, 1.0], 2) is None
    assert auc([0.9, 0.8, 0.1], [1, 1, 0]) == 1.0
    assert auc([0.9], [1]) is None


def test_grouped_folds_keep_questions_together():
    groups = ["a", "a", "b", "c", "c", "d"]
    folds = grouped_folds(groups, 2)
    assert set(folds) == {"a", "b", "c", "d"}
    assert set(folds.values()) == {0, 1}


def test_section_features():
    assert section_kind("4 Experiments", "pdf") == "results"
    assert section_kind("2 Related Work", "pdf") == "related"
    assert section_kind("Abstract", "abstract") == "abstract"
    values = chunk_features(semantic=0.8, similarity=0.7, recency=0.4, feedback=0.5, keywords=["lora", "rank"],
                            text="LoRA uses a low rank update.", title="LoRA", section="3 Method", source="pdf",
                            recency_intent=True)
    assert set(values) == set(FEATURE_NAMES)
    assert values["lexical_overlap"] == 1.0 and values["title_overlap"] == 0.5
    assert values["section_method"] == 1.0 and values["recency_x_intent"] == 0.4


def test_held_out_test_queries_never_become_training_examples(db, settings):
    seed_training_data(db, questions=4, experiment_run="exp")
    trainer = RankerTrainer(settings)
    train_examples = len(trainer.collect_examples(db, "exp"))
    for record in db.query(QueryRecord).filter(QueryRecord.experiment_run == "exp").limit(2):
        record.phase = "test"
    db.commit()
    remaining = trainer.collect_examples(db, "exp")
    assert len(remaining) == train_examples // 2
    test_ids = {r.id for r in db.query(QueryRecord).filter(QueryRecord.phase == "test")}
    assert not {e.query_id for e in remaining} & test_ids


def test_held_out_test_labels_do_not_feed_the_feedback_memory(db, settings):
    paper = make_paper(db, "2501.07777", ("target chunk",))
    chunk_id = paper.chunks[0].id
    vector = [1.0, 0.0]

    def judged(phase):
        record = QueryRecord(text=f"{phase} question", mode="proposed", status="completed", alpha=0.7, beta=0.15,
                             gamma=0.15, experiment_run="exp", phase=phase, embedding=vector)
        record.retrieved = [RetrievedChunk(chunk_id=chunk_id, rank=1, similarity=0.9, semantic_score=0.9,
                                           recency_score=0.5, feedback_score=0.5, final_score=0.9,
                                           judged_relevance=1.0)]
        db.add(record)
        db.commit()

    judged("test")
    scores = feedback_scores(db, [chunk_id], [0.9, 0.1], 2.0, 0.3, experiment_run="exp")
    assert scores[chunk_id] == pytest.approx(0.5)
    judged("train")
    scores = feedback_scores(db, [chunk_id], [0.9, 0.1], 2.0, 0.3, experiment_run="exp")
    assert scores[chunk_id] > 0.5


def test_trainer_waits_for_enough_data(db, settings):
    seed_training_data(db, questions=2)
    report = RankerTrainer(settings).train(db, None)
    assert not report.trained and "need" in report.reason
    assert db.query(RankerModel).count() == 0


def test_trainer_promotes_a_model_that_beats_the_heuristic(db, settings):
    seed_training_data(db)
    trainer = RankerTrainer(settings)
    report = trainer.train(db, None)
    assert report.trained, report.reason
    model = active_model(db, None)
    assert model.id == report.model.id
    assert report.metrics["cv_ndcg"] > report.metrics["incumbent_ndcg"]
    assert report.metrics["incumbent"] == "heuristic"
    coefficients = report.metrics["coefficients"]
    assert coefficients["lexical_overlap"] > abs(coefficients["semantic"])
    assert model_score(model, features(0.1, 0.9)) > model_score(model, features(0.9, 0.1))


def test_trainer_rejects_a_model_that_does_not_beat_the_incumbent(db, settings):
    seed_training_data(db)
    trainer = RankerTrainer(settings)
    first = trainer.train(db, None).model
    second = trainer.train(db, None)
    assert not second.trained and second.model.status == "rejected"
    assert second.metrics["incumbent"] == f"model #{first.id}"
    assert active_model(db, None).id == first.id


def test_noise_is_rarely_promoted(tmp_path):
    from app.core.config import Settings
    from app.core.database import create_db_engine, create_session_factory
    from app.models import create_tables

    promoted = 0
    for seed in range(1, 61):
        settings = Settings(_env_file=None, environment="test", data_dir=tmp_path / str(seed))
        settings.ensure_dirs()
        engine = create_db_engine(settings.database_url)
        create_tables(engine)
        with create_session_factory(engine)() as session:
            seed_training_data(session, informative=False, seed=seed)
            report = RankerTrainer(settings).train(session, None)
            promoted += report.trained
            if not report.trained:
                assert "rejected" in report.reason
        engine.dispose()
    assert promoted <= 6


def test_models_are_scoped_to_experiment_runs(db, settings):
    seed_training_data(db, experiment_run="exp")
    trainer = RankerTrainer(settings)
    assert trainer.train(db, None).examples == 0
    assert trainer.train(db, "exp").trained
    assert active_model(db, None) is None and active_model(db, "exp") is not None


def test_chunk_feedback_overrides_judge_labels(db, settings):
    from app.models import Feedback

    seed_training_data(db, questions=1, per_query=4)
    record = db.query(QueryRecord).one()
    target = record.retrieved[0]
    db.add(Feedback(query_id=record.id, chunk_id=target.chunk_id, rating=1))
    db.commit()
    examples = RankerTrainer(settings).collect_examples(db, None)
    labelled = [e for e in examples if e.from_feedback]
    assert len(labelled) == 1 and labelled[0].label == 1.0
    assert labelled[0].weight == settings.ranker_feedback_weight


def test_exploration_weights_are_inverse_propensity_and_capped(db, settings):
    seed_training_data(db, questions=1, per_query=3)
    rows = db.query(RetrievedChunk).order_by(RetrievedChunk.rank).all()
    rows[1].explored, rows[1].propensity = True, 0.5
    rows[2].explored, rows[2].propensity = True, 0.01
    db.commit()
    weights = [e.weight for e in RankerTrainer(settings).collect_examples(db, None)]
    assert weights == [1.0, 2.0, settings.ranker_max_ips_weight]


def store_signal(db, embedding, chunk_id, relevance, experiment_run=None, created_at=None):
    record = QueryRecord(text="q", mode="proposed", status="completed", alpha=0.7, beta=0.15, gamma=0.15,
                         embedding=embedding, experiment_run=experiment_run)
    if created_at is not None:
        record.created_at = created_at
    record.retrieved = [RetrievedChunk(chunk_id=chunk_id, rank=1, similarity=0.5, semantic_score=1,
                                       recency_score=1, feedback_score=0.5, final_score=1, judged_relevance=relevance)]
    db.add(record)
    db.commit()


def test_duplicate_questions_do_not_leak_labels_in_experiments(db):
    make_paper(db, "2501.00001", ("chunk",))
    store_signal(db, [1.0, 0.0], "2501.00001#0", 1.0, experiment_run="exp")
    ids = ["2501.00001#0"]
    leaked = feedback_scores(db, ids, [1.0, 0.0], 2.0, 0.3, experiment_run="exp")
    guarded = feedback_scores(db, ids, [1.0, 0.0], 2.0, 0.3, experiment_run="exp", duplicate_similarity=0.97)
    related = feedback_scores(db, ids, [0.9, 0.43589], 2.0, 0.3, experiment_run="exp", duplicate_similarity=0.97)
    assert leaked["2501.00001#0"] > 0.5
    assert guarded["2501.00001#0"] == 0.5
    assert related["2501.00001#0"] > 0.5


def test_old_feedback_decays(db):
    make_paper(db, "2501.00001", ("chunk",))
    store_signal(db, [1.0, 0.0], "2501.00001#0", 1.0, created_at=NOW - timedelta(days=360))
    fresh = feedback_scores(db, ["2501.00001#0"], [1.0, 0.0], 2.0, 0.3)
    decayed = feedback_scores(db, ["2501.00001#0"], [1.0, 0.0], 2.0, 0.3, half_life_days=180)
    assert 0.5 < decayed["2501.00001#0"] < fresh["2501.00001#0"]


def judge_with_extras(prompt):
    import re

    numbers = sorted({int(n) for n in re.findall(r"^\[(\d+)\]", prompt, re.MULTILINE)})
    return {
        "chunks": [{"evidence": n, "relevance": "relevant" if n % 2 else "irrelevant", "reason": "r"}
                   for n in numbers],
        "claims": [{"claim": 1, "factual": True, "citations": [{"evidence": 1, "verdict": "supported",
                                                                "reason": "ok"}]}],
        "aspects": [{"aspect": "mechanism", "covered": True}],
        "answer_relevance": 4,
        "answer_relevance_reason": "direct",
        "summary": "fine",
    }


@pytest.fixture
def explore_client(settings):
    tuned = settings.model_copy(update={
        "retrieval_top_k": 2, "max_chunks_per_paper": 1, "exploration_per_query": 2, "self_refine_max_retries": 0,
    })
    papers = [
        arxiv_paper(f"2501.0000{i}", f"Speculative decoding paper {i}",
                    f"Speculative decoding variant {i} drafts tokens with model {i}.", NOW - timedelta(days=10 * i))
        for i in range(1, 7)
    ]
    llm = ScriptedLLM({"answer": "Speculative decoding drafts tokens [1].", "insufficient_evidence": False})
    judge = ScriptedLLM(judge_with_extras)
    services = build_services(tuned, embedder=HashEmbedder(), llm=llm, evaluator_llm=judge)
    services.retrieval.paper_retriever = PaperRetriever(tuned, FakeArxivClient(papers))
    with TestClient(create_app(tuned, services)) as client:
        client.judge = judge
        yield client


def test_exploration_chunks_are_labelled_but_never_shown(explore_client):
    body = explore_client.post("/api/query", json={"query": "How does speculative decoding draft tokens?"}).json()
    assert body["status"] == "completed"
    assert len(body["retrieved"]) == 2 and body["explored"] == 2
    judge_prompt = explore_client.judge.prompts[-1][1]
    assert "Additional excerpts" in judge_prompt and "[4]" in judge_prompt
    assert body["evaluation"]["retrieval_precision"] == 0.5
    with explore_client.app.state.session_factory() as session:
        rows = session.get(QueryRecord, body["id"]).retrieved
        explored = [r for r in rows if r.explored]
        assert [r.rank for r in explored] == [3, 4]
        assert all(r.judged_relevance is not None for r in explored)
        assert all(r.propensity == pytest.approx(2 / 4) for r in explored)
        assert all(set(r.features) == set(FEATURE_NAMES) for r in rows)
    hidden = {"query_id": body["id"], "rating": 1, "chunk_id": explored[0].chunk_id}
    assert explore_client.post("/api/feedback", json=hidden).status_code == 422


def test_frozen_and_baseline_queries_do_not_explore(explore_client):
    frozen = explore_client.post("/api/query", json={"query": "How does speculative decoding draft tokens?",
                                                     "learn": False}).json()
    baseline = explore_client.post("/api/query", json={"query": "How does speculative decoding draft tokens?",
                                                       "mode": "baseline"}).json()
    assert frozen["explored"] == 0 and baseline["explored"] == 0


def test_active_model_drives_proposed_ranking(explore_client):
    with explore_client.app.state.session_factory() as session:
        model = RankerModel(
            status="active", feature_names=list(FEATURE_NAMES),
            coefficients=[-5.0 if name == "semantic" else 0.0 for name in FEATURE_NAMES], intercept=0.0,
            feature_means=[0.0] * len(FEATURE_NAMES), feature_scales=[1.0] * len(FEATURE_NAMES),
            examples=100, queries=10, metrics={},
        )
        session.add(model)
        session.commit()
        model_id = model.id
    proposed = explore_client.post("/api/query", json={"query": "How does speculative decoding draft tokens?",
                                                       "learn": False}).json()
    baseline = explore_client.post("/api/query", json={"query": "How does speculative decoding draft tokens?",
                                                       "mode": "baseline"}).json()
    assert proposed["ranker_model_id"] == model_id and baseline["ranker_model_id"] is None
    assert proposed["retrieved"][0]["semantic_score"] < baseline["retrieved"][0]["semantic_score"]


def test_ranker_endpoints(client, db):
    seed_training_data(db)
    status = client.get("/api/ranker").json()
    assert status["active"] is None and status["labelled_examples"] == 16 * 8
    trained = client.post("/api/ranker/train", json={}).json()
    assert trained["promoted"] and trained["model"]["status"] == "active"
    first_id = trained["model"]["id"]
    assert client.post("/api/ranker/deactivate").status_code == 204
    assert client.get("/api/ranker").json()["active"] is None
    restored = client.post(f"/api/ranker/models/{first_id}/activate").json()
    assert restored["status"] == "active"
    assert client.get("/api/ranker").json()["active"]["id"] == first_id
    assert client.post("/api/ranker/models/999/activate").status_code == 404


def test_merge_rescores_against_the_original_question(services, db, settings):
    papers = [
        arxiv_paper("2501.00011", "Speculative decoding drafts", "Speculative decoding drafts tokens quickly.",
                    NOW - timedelta(days=5)),
        arxiv_paper("2501.00012", "KV cache compression", "Compressing the KV cache reduces memory.",
                    NOW - timedelta(days=5)),
    ]
    services.retrieval.paper_retriever = PaperRetriever(settings, FakeArxivClient(papers))
    primary = services.retrieval.run(db, "speculative decoding drafts", "proposed")
    secondary = services.retrieval.run(db, "kv cache compression memory", "proposed")
    merged = services.retrieval.merge(db, primary, secondary)
    expected = services.vector_store.similarities(primary.query_vector, [c.chunk_id for c in merged.candidates])
    assert all(c.similarity == pytest.approx(expected[c.chunk_id]) for c in merged.candidates)
    assert merged.selected[0].paper_id == "2501.00011"
