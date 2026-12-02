import os
from dataclasses import dataclass
from urllib.parse import urlparse
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]

AI_ML_CATEGORIES = ["cs.AI", "cs.LG", "cs.CL", "cs.CV", "cs.NE", "stat.ML"]


Provider = Literal["anthropic", "openai_compatible"]
LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1", "host.docker.internal"}


@dataclass(frozen=True)
class LLMEndpoint:
    provider: Provider
    model: str
    api_key: str | None
    base_url: str | None

    @property
    def configured(self) -> bool:
        if self.provider == "openai_compatible":
            return bool(self.base_url)
        return bool(self.api_key or os.environ.get("ANTHROPIC_API_KEY"))

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"


def is_local(base_url: str | None) -> bool:
    return bool(base_url) and (urlparse(base_url).hostname or "") in LOCAL_HOSTS


def derive_endpoint(
    base: LLMEndpoint,
    provider: Provider | None,
    model: str | None,
    api_key: SecretStr | None,
    base_url: str | None,
) -> LLMEndpoint:
    provider = provider or base.provider
    same_provider = provider == base.provider
    same_service = same_provider and (not base_url or base_url == base.base_url)
    return LLMEndpoint(
        provider=provider,
        model=model or base.model,
        api_key=api_key.get_secret_value() if api_key else (base.api_key if same_service else None),
        base_url=base_url or (base.base_url if same_provider else None),
    )


def check_role(role: str, prefix: str, endpoint: LLMEndpoint, base: LLMEndpoint) -> None:
    if endpoint.provider == "openai_compatible" and not endpoint.base_url:
        raise ValueError(f"{prefix}_BASE_URL is required when the {role} uses openai_compatible")
    if endpoint == base or endpoint.api_key:
        return
    if endpoint.provider == "anthropic":
        if endpoint.provider != base.provider and not os.environ.get("ANTHROPIC_API_KEY"):
            raise ValueError(f"the {role} uses a different provider, so {prefix}_API_KEY is required")
        return
    if endpoint.base_url != base.base_url and base.api_key and not is_local(endpoint.base_url):
        raise ValueError(
            f"the {role} uses a different service ({endpoint.base_url}) than the model it would inherit a key "
            f"from, so {prefix}_API_KEY is required; the other key is never sent to a different service"
        )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    app_name: str = "Self-Improving RAG for Scientific Research Literature"
    environment: Literal["development", "test", "production"] = "development"
    cors_origins: list[str] = ["http://localhost:5173"]

    data_dir: Path = PROJECT_ROOT / "data"

    arxiv_categories: list[str] = Field(default_factory=lambda: list(AI_ML_CATEGORIES))
    arxiv_max_results: int = Field(20, ge=1, le=100)
    arxiv_recency_days: int | None = Field(1095, ge=1)
    arxiv_request_delay_seconds: float = Field(3.0, ge=0)
    arxiv_api_url: str = "https://export.arxiv.org/api/query"
    arxiv_user_agent: str = "self-improving-rag/1.0 (academic research prototype)"
    paper_search_fallback: Literal["openalex", "none"] = "openalex"
    openalex_api_url: str = "https://api.openalex.org/works"
    arxiv_oai_url: str = "https://oaipmh.arxiv.org/oai"
    arxiv_timeout_seconds: float = Field(30.0, gt=0)
    arxiv_max_attempts: int = Field(5, ge=1, le=10)
    arxiv_backoff_seconds: float = Field(10.0, ge=0)
    arxiv_cache_ttl_hours: float = Field(24.0, ge=0)
    arxiv_min_results: int = Field(5, ge=0)
    arxiv_max_keywords: int = Field(5, ge=1, le=10)

    max_pdf_pages: int = Field(30, ge=1)
    pdf_max_papers_per_query: int = Field(8, ge=0)
    pdf_max_bytes: int = Field(25_000_000, ge=100_000)
    pdf_download_delay_seconds: float = Field(1.0, ge=0)
    min_extracted_chars: int = Field(2000, ge=0)
    chunk_size_chars: int = Field(1200, ge=200)
    chunk_overlap_chars: int = Field(200, ge=0)

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(32, ge=1)
    embedding_device: str | None = None
    chroma_collection: str = "chunks"
    retrieval_candidate_pool: int = Field(40, ge=1)
    retrieval_top_k: int = Field(8, ge=1)

    llm_provider: Provider = "anthropic"
    llm_model: str = "claude-opus-5"
    llm_api_key: SecretStr | None = None
    llm_base_url: str | None = None
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    llm_fallbacks: bool = True
    llm_temperature: float = Field(0.0, ge=0, le=1)
    llm_max_tokens: int = Field(16000, ge=256)
    llm_timeout_seconds: float = Field(300.0, gt=0)
    llm_max_attempts: int = Field(6, ge=1, le=12)
    llm_backoff_seconds: float = Field(2.0, ge=0)
    evaluator_provider: Provider | None = None
    evaluator_model: str | None = None
    evaluator_api_key: SecretStr | None = None
    evaluator_base_url: str | None = None
    audit_provider: Provider | None = None
    audit_model: str | None = None
    audit_api_key: SecretStr | None = None
    audit_base_url: str | None = None

    alpha_init: float = Field(0.70, ge=0, le=1)
    beta_init: float = Field(0.15, ge=0, le=1)
    gamma_init: float = Field(0.15, ge=0, le=1)
    alpha_min: float = Field(0.45, ge=0, le=1)
    weight_min: float = Field(0.05, ge=0, le=1)
    weight_max: float = Field(0.90, ge=0, le=1)
    weight_learning_rate: float = Field(0.10, gt=0, le=0.5)
    weight_prior_strength: float = Field(0.25, ge=0, le=1)
    adaptation_min_labels: int = Field(3, ge=2)
    recency_half_life_days: float = Field(365.0, gt=0)
    max_chunks_per_paper: int = Field(3, ge=1)
    feedback_prior_strength: float = Field(2.0, gt=0)
    feedback_similarity_threshold: float = Field(0.3, ge=0, lt=1)
    paper_feedback_weight: float = Field(0.25, ge=0, le=1)
    semantic_calibration_floor: float = Field(0.20, ge=0, lt=1)
    self_refine_max_retries: int = Field(1, ge=0, le=3)
    self_refine_min_groundedness: float = Field(0.75, ge=0, le=1)
    self_refine_min_coverage: float = Field(0.60, ge=0, le=1)
    feedback_half_life_days: float | None = Field(180.0, gt=0)
    experiment_duplicate_similarity: float | None = Field(0.97, gt=0, le=1)

    exploration_per_query: int = Field(2, ge=0, le=10)
    exploration_seed: int = 13
    ranker_enabled: bool = True
    ranker_min_examples: int = Field(60, ge=10)
    ranker_min_queries: int = Field(8, ge=4)
    ranker_retrain_every: int = Field(20, ge=1)
    ranker_cv_folds: int = Field(4, ge=2, le=10)
    ranker_l2: float = Field(1.0, ge=0)
    ranker_promotion_margin: float = Field(0.005, ge=0, le=0.5)
    ranker_promotion_confidence: float = Field(0.95, ge=0.5, lt=1)
    ranker_max_ips_weight: float = Field(5.0, ge=1)
    ranker_feedback_weight: float = Field(2.0, gt=0)

    @model_validator(mode="after")
    def check_consistency(self) -> "Settings":
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("chunk_overlap_chars must be smaller than chunk_size_chars")
        if self.experiment_duplicate_similarity is not None and (
            self.experiment_duplicate_similarity <= self.feedback_similarity_threshold
        ):
            raise ValueError("experiment_duplicate_similarity must exceed feedback_similarity_threshold")
        if self.retrieval_top_k > self.retrieval_candidate_pool:
            raise ValueError("retrieval_top_k cannot exceed retrieval_candidate_pool")
        if not self.weight_min < self.weight_max:
            raise ValueError("weight_min must be smaller than weight_max")
        if not 3 * self.weight_min <= 1 <= 3 * self.weight_max:
            raise ValueError("weight bounds make alpha + beta + gamma = 1 impossible")
        if not self.weight_min <= self.alpha_min <= self.weight_max:
            raise ValueError("alpha_min must be within [weight_min, weight_max]")
        if self.alpha_min + 2 * self.weight_min > 1 + 1e-6:
            raise ValueError("alpha_min + 2 * weight_min cannot exceed 1")
        for name in ("alpha_init", "beta_init", "gamma_init"):
            value = getattr(self, name)
            if not self.weight_min <= value <= self.weight_max:
                raise ValueError(f"{name}={value} is outside [{self.weight_min}, {self.weight_max}]")
        if abs(self.alpha_init + self.beta_init + self.gamma_init - 1) > 1e-6:
            raise ValueError("alpha_init + beta_init + gamma_init must sum to 1")
        if self.llm_provider == "openai_compatible" and not self.llm_base_url:
            raise ValueError("LLM_BASE_URL is required when LLM_PROVIDER=openai_compatible")
        if self.llm_configured:
            check_role("evaluator", "EVALUATOR", self.evaluator_endpoint, self.generator_endpoint)
        audit = self.audit_endpoint
        if audit is not None:
            check_role("audit judge", "AUDIT", audit, self.evaluator_endpoint)
            if audit == self.evaluator_endpoint:
                raise ValueError("the audit judge must be a different model from the learning judge (EVALUATOR_*)")
        unknown = set(self.arxiv_categories) - set(AI_ML_CATEGORIES)
        if unknown:
            raise ValueError(f"unsupported arXiv categories: {sorted(unknown)}")
        return self

    @property
    def generator_endpoint(self) -> LLMEndpoint:
        return LLMEndpoint(
            provider=self.llm_provider,
            model=self.llm_model,
            api_key=self.llm_api_key.get_secret_value() if self.llm_api_key else None,
            base_url=self.llm_base_url,
        )

    @property
    def evaluator_endpoint(self) -> LLMEndpoint:
        return derive_endpoint(
            self.generator_endpoint,
            self.evaluator_provider,
            self.evaluator_model,
            self.evaluator_api_key,
            self.evaluator_base_url,
        )

    @property
    def audit_endpoint(self) -> LLMEndpoint | None:
        if not (self.audit_provider or self.audit_model or self.audit_base_url):
            return None
        return derive_endpoint(
            self.evaluator_endpoint, self.audit_provider, self.audit_model, self.audit_api_key, self.audit_base_url
        )

    @property
    def separate_evaluator(self) -> bool:
        return self.evaluator_endpoint != self.generator_endpoint

    @property
    def llm_configured(self) -> bool:
        return self.generator_endpoint.configured

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "rag.db"

    @property
    def database_url(self) -> str:
        return f"sqlite:///{self.sqlite_path}"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def pdf_dir(self) -> Path:
        return self.data_dir / "pdfs"

    @property
    def paper_cache_dir(self) -> Path:
        return self.data_dir / "papers"

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.chroma_dir, self.pdf_dir, self.paper_cache_dir):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
