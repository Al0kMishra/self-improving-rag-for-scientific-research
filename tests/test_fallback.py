from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from sqlalchemy import create_engine, inspect, text

from app.models import ArxivSearchCache, create_tables
from app.services.arxiv_client import ArxivClient, ArxivError, ArxivSearchResult
from app.services.paper_retrieval import PaperRetriever, search_source
from app.services.scholarly_fallback import (
    FALLBACK_SOURCE,
    OpenAlexArxivSearch,
    arxiv_ids,
    parse_raw_record,
)
from tests.fakes import arxiv_paper

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


def raw_record(paper_id, categories="cs.LG cs.AI", first="Fri, 01 Dec 2023 18:01:34 GMT",
               last="Fri, 31 May 2024 17:55:27 GMT", title="Mamba: Linear-Time Sequence Modeling"):
    versions = f'<version version="v1"><date>{first}</date></version>'
    if last:
        versions += f'<version version="v2"><date>{last}</date></version>'
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/"><GetRecord><record><metadata>
<arXivRaw xmlns="http://arxiv.org/OAI/arXivRaw/"><id>{paper_id}</id>{versions}
<title>{title}</title><authors>Albert Gu and Tri Dao</authors><categories>{categories}</categories>
<abstract>  Selective   state spaces. </abstract></arXivRaw></metadata></record></GetRecord></OAI-PMH>"""


MISSING = """<?xml version="1.0"?><OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
<error code="idDoesNotExist">no such record</error></OAI-PMH>"""


def work(paper_id):
    return {"id": f"https://openalex.org/W{paper_id}", "ids": {"arxiv": f"https://arxiv.org/abs/{paper_id}"},
            "locations": []}


def test_parse_raw_record_uses_arxiv_metadata():
    paper = parse_raw_record(raw_record("2312.00752"))
    assert (paper.id, paper.version, paper.primary_category) == ("2312.00752", "v2", "cs.LG")
    assert paper.categories == ["cs.LG", "cs.AI"] and paper.authors == ["Albert Gu", "Tri Dao"]
    assert paper.published_at == datetime(2023, 12, 1, 18, 1, 34, tzinfo=timezone.utc)
    assert paper.updated_at == datetime(2024, 5, 31, 17, 55, 27, tzinfo=timezone.utc)
    assert paper.pdf_url == "https://arxiv.org/pdf/2312.00752v2" and paper.abstract == "Selective state spaces."
    assert parse_raw_record(MISSING) is None
    with pytest.raises(ArxivError):
        parse_raw_record("<not xml")


def test_arxiv_ids_come_from_ids_doi_and_locations():
    assert arxiv_ids({"ids": {"arxiv": "https://arxiv.org/abs/2312.00752"}}) == ["2312.00752"]
    assert arxiv_ids({"doi": "https://doi.org/10.48550/arxiv.2404.16112"}) == ["2404.16112"]
    assert arxiv_ids({"locations": [{"landing_page_url": "http://arxiv.org/abs/cs/0101001v2"}]}) == ["cs/0101001"]
    assert arxiv_ids({"locations": [{"landing_page_url": "https://proceedings.mlr.press/x.html"}]}) == []


def scholarly_transport(works, records, calls):
    def handler(request):
        calls.append(request)
        if request.url.host == "api.openalex.org":
            return httpx.Response(200, json={"results": works})
        identifier = parse_qs(urlparse(str(request.url)).query)["identifier"][0].removeprefix("oai:arXiv.org:")
        return httpx.Response(200, text=records.get(identifier, MISSING))
    return httpx.MockTransport(handler)


@pytest.fixture
def fast(settings):
    return settings.model_copy(update={"arxiv_max_attempts": 2, "arxiv_backoff_seconds": 0})


def test_fallback_keeps_arxiv_category_and_recency_filters(fast):
    calls = []
    records = {
        "2401.00001": raw_record("2401.00001", first="Mon, 01 Jan 2024 00:00:00 GMT", last=None),
        "2401.00002": raw_record("2401.00002", categories="math.CO", first="Mon, 01 Jan 2024 00:00:00 GMT"),
        "1901.00003": raw_record("1901.00003", first="Tue, 01 Jan 2019 00:00:00 GMT", last=None),
        "2402.00004": raw_record("2402.00004", categories="stat.ML math.ST", first="Thu, 01 Feb 2024 00:00:00 GMT"),
    }
    works = [work(i) for i in ("2401.00001", "2401.00002", "1901.00003", "2499.99999", "2402.00004")]
    search = OpenAlexArxivSearch(fast, httpx.Client(transport=scholarly_transport(works, records, calls)))
    result = search.search(["mamba", "state", "space"], fast.arxiv_categories, 1095, 20, now=NOW)
    assert [p.id for p in result.papers] == ["2401.00001", "2402.00004"]
    openalex = parse_qs(urlparse(str(calls[0].url)).query)
    assert openalex["search"] == ["mamba state space"]
    assert "locations.source.id:S4306400194" in openalex["filter"][0]
    assert "from_publication_date:2023-12-02" in openalex["filter"][0]
    assert all(c.url.host == "oaipmh.arxiv.org" for c in calls[1:])
    assert all(parse_qs(urlparse(str(c.url)).query)["metadataPrefix"] == ["arXivRaw"] for c in calls[1:])


def test_fallback_stops_at_max_results(fast):
    calls = []
    ids = [f"2401.0000{i}" for i in range(1, 6)]
    records = {i: raw_record(i, first="Mon, 01 Jan 2024 00:00:00 GMT", last=None) for i in ids}
    search = OpenAlexArxivSearch(fast, httpx.Client(transport=scholarly_transport([work(i) for i in ids], records,
                                                                                  calls)))
    assert len(search.search(["mamba"], fast.arxiv_categories, None, 2, now=NOW).papers) == 2
    assert len(calls) == 1 + 2


def blocked_client(settings, calls):
    def handler(request):
        calls.append(request)
        return httpx.Response(403)
    return ArxivClient(settings, httpx.Client(transport=httpx.MockTransport(handler)))


class FakeFallback:
    name = FALLBACK_SOURCE

    def __init__(self, papers=None, error=None):
        self.papers, self.error, self.calls = papers or [], error, []

    def search(self, keywords, categories, recency_days, max_results):
        self.calls.append((keywords, categories, recency_days, max_results))
        if self.error:
            raise self.error
        return ArxivSearchResult(total_results=len(self.papers), papers=list(self.papers))


QUESTION = "How do state space models like Mamba compare to transformers on long sequences?"


def mamba_papers():
    return [arxiv_paper(f"2312.0075{i}", f"Mamba {i}", "Selective state spaces.", NOW - timedelta(days=300 + i))
            for i in range(3)]


def test_blocked_arxiv_api_falls_back_and_records_the_source(fast, db):
    api_calls, fallback = [], FakeFallback(mamba_papers())
    retriever = PaperRetriever(fast, blocked_client(fast, api_calls), fallback)
    result = retriever.retrieve(db, QUESTION)
    assert result.source == FALLBACK_SOURCE and not result.from_cache and len(result.papers) == 3
    assert result.search_query.startswith(f"{FALLBACK_SOURCE}: ")
    assert len(api_calls) == 1 and fallback.calls[0][1] == fast.arxiv_categories
    assert search_source(db, fast, QUESTION) == FALLBACK_SOURCE
    again = retriever.retrieve(db, QUESTION)
    assert again.from_cache and again.source == FALLBACK_SOURCE
    assert [p.id for p in again.papers] == [p.id for p in result.papers]
    assert len(api_calls) == 1 and len(fallback.calls) == 1


@pytest.mark.parametrize("fallback, message", [
    (FakeFallback(), "found no matching arXiv papers"),
    (FakeFallback(error=ArxivError("OpenAlex returned HTTP 503")), "also failed: OpenAlex returned HTTP 503"),
])
def test_failed_or_empty_fallback_caches_nothing(fast, db, fallback, message):
    retriever = PaperRetriever(fast, blocked_client(fast, []), fallback)
    with pytest.raises(ArxivError, match=message):
        retriever.retrieve(db, QUESTION)
    assert db.query(ArxivSearchCache).count() == 0


def test_working_arxiv_api_never_uses_the_fallback(fast, db):
    from tests.fakes import FakeArxivClient

    fallback = FakeFallback(mamba_papers())
    result = PaperRetriever(fast, FakeArxivClient(mamba_papers()), fallback).retrieve(db, QUESTION)
    assert result.source == "arxiv_api" and fallback.calls == []


def test_fallback_is_on_by_default_and_can_be_disabled(settings):
    assert isinstance(PaperRetriever(settings.model_copy(update={"paper_search_fallback": "openalex"})).fallback,
                      OpenAlexArxivSearch)
    assert PaperRetriever(settings).fallback is None


def test_existing_search_cache_rows_are_labelled_as_arxiv_api(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'legacy.db'}")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE arxiv_search_cache (key VARCHAR(64) PRIMARY KEY, search_query TEXT, "
                                "paper_ids JSON, fetched_at DATETIME)"))
        connection.execute(text("INSERT INTO arxiv_search_cache VALUES ('k', 'q', '[]', '2026-01-01 00:00:00')"))
    create_tables(engine)
    assert "source" in {c["name"] for c in inspect(engine).get_columns("arxiv_search_cache")}
    with engine.connect() as connection:
        assert connection.execute(text("SELECT source FROM arxiv_search_cache")).scalar() == "arxiv_api"
