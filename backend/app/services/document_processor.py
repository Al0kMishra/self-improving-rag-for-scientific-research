import logging
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models import Chunk, Citation, Feedback, Paper, RetrievedChunk
from app.services.chunking import ChunkDraft, chunk_blocks
from app.services.pdf_extractor import PdfExtractionError, TextBlock, extract_blocks
from app.services.pdf_fetcher import PdfFetcher, PdfFetchError

logger = logging.getLogger(__name__)


@dataclass
class ProcessingReport:
    processed: list[str]
    full_text: list[str]
    abstract_only: list[str]
    skipped: list[str]


def referenced_chunk_ids(session: Session, chunk_ids: list[str]) -> set[str]:
    if not chunk_ids:
        return set()
    referenced: set[str] = set()
    for column in (RetrievedChunk.chunk_id, Citation.chunk_id, Feedback.chunk_id):
        referenced.update(session.scalars(select(column).where(column.in_(chunk_ids)).distinct()))
    return referenced


def replace_chunks(session: Session, paper: Paper, drafts: list[tuple[ChunkDraft, str]]) -> None:
    wanted: dict[str, tuple[ChunkDraft, str]] = {}
    for draft, source in drafts:
        wanted.setdefault(Chunk.content_id(paper.id, source, draft.section, draft.text), (draft, source))

    existing = {chunk.id: chunk for chunk in paper.chunks}
    referenced = referenced_chunk_ids(session, [cid for cid in existing if cid not in wanted])
    parked = min([chunk.chunk_index for chunk in paper.chunks] + [0])
    for chunk in paper.chunks:
        if chunk.chunk_index >= 0:
            parked -= 1
            chunk.chunk_index = parked
    session.flush()

    for chunk_id, chunk in existing.items():
        if chunk_id in wanted:
            continue
        if chunk_id in referenced:
            chunk.superseded = True
        else:
            paper.chunks.remove(chunk)
    session.flush()

    for index, (chunk_id, (draft, source)) in enumerate(wanted.items()):
        chunk = existing.get(chunk_id)
        if chunk is None:
            chunk = Chunk(id=chunk_id, text=draft.text)
            paper.chunks.append(chunk)
        chunk.chunk_index = index
        chunk.section = draft.section
        chunk.page = draft.page
        chunk.source = source
        chunk.superseded = False
    session.flush()


class DocumentProcessor:
    def __init__(self, settings: Settings, fetcher: PdfFetcher | None = None):
        self.settings = settings
        self.fetcher = fetcher or PdfFetcher(settings)

    def needs_processing(self, paper: Paper, want_full_text: bool) -> bool:
        if paper.text_status == "pending":
            return True
        return want_full_text and paper.text_status == "abstract_only" and paper.pdf_error is None

    def _full_text_drafts(self, paper: Paper) -> list[ChunkDraft]:
        path = self.fetcher.fetch(paper.id, paper.version, paper.pdf_url)
        blocks = [
            block
            for block in extract_blocks(path, self.settings.max_pdf_pages)
            if not (block.section or "").lower().endswith("abstract")
        ]
        if sum(len(block.text) for block in blocks) < self.settings.min_extracted_chars:
            raise PdfExtractionError("too little text extracted, likely a scanned or image-only PDF")
        return chunk_blocks(blocks, self.settings.chunk_size_chars, self.settings.chunk_overlap_chars)

    def _abstract_drafts(self, paper: Paper) -> list[ChunkDraft]:
        block = TextBlock(page=None, section="Abstract", text=paper.abstract)
        return chunk_blocks([block], self.settings.chunk_size_chars, self.settings.chunk_overlap_chars)

    def process(self, session: Session, paper: Paper, want_full_text: bool) -> bool:
        abstract = self._abstract_drafts(paper)
        body: list[ChunkDraft] = []
        paper.pdf_error = None
        if want_full_text and paper.pdf_url:
            try:
                body = self._full_text_drafts(paper)
            except (PdfFetchError, PdfExtractionError) as exc:
                paper.pdf_error = str(exc)[:500]
                logger.warning("full text unavailable for %s: %s", paper.id, exc)
        elif want_full_text:
            paper.pdf_error = "no PDF link"

        replace_chunks(session, paper, [(d, "abstract") for d in abstract] + [(d, "pdf") for d in body])
        paper.indexed_model = None
        paper.text_status = "extracted" if body else "abstract_only"
        session.commit()
        return bool(body)

    def process_papers(self, session: Session, papers: list[Paper]) -> ProcessingReport:
        report = ProcessingReport([], [], [], [])
        for position, paper in enumerate(papers):
            want_full_text = position < self.settings.pdf_max_papers_per_query
            if not self.needs_processing(paper, want_full_text):
                report.skipped.append(paper.id)
                continue
            got_full_text = self.process(session, paper, want_full_text)
            report.processed.append(paper.id)
            (report.full_text if got_full_text else report.abstract_only).append(paper.id)
        return report
