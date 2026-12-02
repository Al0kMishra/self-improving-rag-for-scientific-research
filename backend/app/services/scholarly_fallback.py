import logging
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import httpx

from app.core.config import Settings
from app.services.arxiv_client import ArxivError, ArxivPaper, ArxivSearchResult, wait_for_arxiv_slot

logger = logging.getLogger(__name__)

FALLBACK_SOURCE = "openalex+arxiv_oai"
OPENALEX_ARXIV_SOURCE = "S4306400194"
RETRY_STATUSES = {429, 500, 502, 503, 504}
RAW_NS = {"oai": "http://www.openarchives.org/OAI/2.0/", "raw": "http://arxiv.org/OAI/arXivRaw/"}
ARXIV_ID = re.compile(
    r"arxiv\.org/(?:abs|pdf)/([a-z\-]+(?:\.[a-z]{2})?/\d{7}|\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE
)
ARXIV_DOI = re.compile(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})", re.IGNORECASE)


def clean(text: str | None) -> str:
    return " ".join((text or "").split())


def arxiv_ids(work: dict) -> list[str]:
    ids = work.get("ids") or {}
    texts = [ids.get("arxiv"), ids.get("doi"), work.get("doi")]
    for location in work.get("locations") or []:
        texts += [location.get("landing_page_url"), location.get("pdf_url")]
    found: list[str] = []
    for text in filter(None, texts):
        for pattern in (ARXIV_ID, ARXIV_DOI):
            match = pattern.search(text)
            if match and match.group(1) not in found:
                found.append(match.group(1))
    return found


def split_authors(text: str) -> list[str]:
    return [name for name in (clean(part) for part in re.split(r",\s*|\s+and\s+", clean(text))) if name]


def parse_raw_record(xml_text: str) -> ArxivPaper | None:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ArxivError(f"invalid arXiv OAI-PMH response: {exc}") from exc
    error = root.find("oai:error", RAW_NS)
    if error is not None:
        if error.get("code") == "idDoesNotExist":
            return None
        raise ArxivError(f"arXiv OAI-PMH error {error.get('code')}: {clean(error.text)}")
    raw = root.find(".//raw:arXivRaw", RAW_NS)
    if raw is None:
        return None
    versions = [
        (version.get("version"), parsedate_to_datetime(clean(version.findtext("raw:date", "", RAW_NS))))
        for version in raw.findall("raw:version", RAW_NS)
    ]
    categories = clean(raw.findtext("raw:categories", "", RAW_NS)).split()
    paper_id = clean(raw.findtext("raw:id", "", RAW_NS))
    if not paper_id or not versions or not categories:
        return None
    latest = versions[-1][0]
    return ArxivPaper(
        id=paper_id,
        version=latest,
        title=clean(raw.findtext("raw:title", "", RAW_NS)),
        authors=split_authors(raw.findtext("raw:authors", "", RAW_NS)),
        abstract=clean(raw.findtext("raw:abstract", "", RAW_NS)),
        categories=categories,
        primary_category=categories[0],
        published_at=versions[0][1],
        updated_at=versions[-1][1],
        abs_url=f"https://arxiv.org/abs/{paper_id}",
        pdf_url=f"https://arxiv.org/pdf/{paper_id}{latest or ''}",
    )


class OpenAlexArxivSearch:
    name = FALLBACK_SOURCE

    def __init__(self, settings: Settings, http: httpx.Client | None = None):
        self.settings = settings
        self.http = http or httpx.Client(
            timeout=settings.arxiv_timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": settings.arxiv_user_agent},
        )

    def _get(self, label: str, url: str, params: dict, polite: bool) -> httpx.Response:
        last_error = "no response"
        for attempt in range(1, self.settings.arxiv_max_attempts + 1):
            if polite:
                wait_for_arxiv_slot(self.settings.arxiv_request_delay_seconds)
            response = None
            try:
                response = self.http.get(url, params=params)
            except httpx.HTTPError as exc:
                last_error = str(exc)
            else:
                if response.status_code == 200:
                    return response
                last_error = f"HTTP {response.status_code}"
                if response.status_code not in RETRY_STATUSES:
                    break
            if attempt == self.settings.arxiv_max_attempts:
                break
            retry_after = response.headers.get("retry-after") if response is not None else None
            wait = min(float(retry_after), 300.0) if retry_after and retry_after.isdigit() else (
                self.settings.arxiv_backoff_seconds * 2 ** (attempt - 1)
            )
            logger.warning("%s request failed (%s), retrying in %.0fs", label, last_error, wait)
            time.sleep(wait)
        raise ArxivError(f"{label} returned {last_error}")

    def candidates(self, keywords: list[str], start: datetime | None, limit: int) -> list[str]:
        filters = [f"locations.source.id:{OPENALEX_ARXIV_SOURCE}"]
        if start is not None:
            filters.append(f"from_publication_date:{start:%Y-%m-%d}")
        params = {
            "search": " ".join(keywords),
            "filter": ",".join(filters),
            "per-page": min(200, limit),
            "select": "id,ids,doi,locations,publication_date",
        }
        works = self._get("OpenAlex", self.settings.openalex_api_url, params, polite=False).json().get("results", [])
        ordered: list[str] = []
        for work in works:
            for paper_id in arxiv_ids(work):
                if paper_id not in ordered:
                    ordered.append(paper_id)
        return ordered

    def record(self, paper_id: str) -> ArxivPaper | None:
        params = {"verb": "GetRecord", "identifier": f"oai:arXiv.org:{paper_id}", "metadataPrefix": "arXivRaw"}
        return parse_raw_record(self._get("arXiv OAI-PMH", self.settings.arxiv_oai_url, params, polite=True).text)

    def search(
        self,
        keywords: list[str],
        categories: list[str],
        recency_days: int | None,
        max_results: int,
        now: datetime | None = None,
    ) -> ArxivSearchResult:
        end = now or datetime.now(timezone.utc)
        start = end - timedelta(days=recency_days) if recency_days is not None else None
        allowed = set(categories)
        papers: list[ArxivPaper] = []
        for paper_id in self.candidates(keywords, start, max_results * 2):
            if len(papers) >= max_results:
                break
            paper = self.record(paper_id)
            if paper is None or not allowed & set(paper.categories):
                continue
            if start is not None and not start <= paper.published_at <= end:
                continue
            papers.append(paper)
        return ArxivSearchResult(total_results=len(papers), papers=papers)
