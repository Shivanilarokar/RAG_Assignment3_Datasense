from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TypeVar

import yaml
from dotenv import load_dotenv

DEFAULT_CHUNK_STRATEGY = "hierarchical"
ALLOWED_CHUNK_STRATEGIES = {"hierarchical"}
DEFAULT_PDF_PARSER_PREFERENCE = "unstructured"
ALLOWED_PDF_PARSERS = {
    "unstructured",
    "unstructured_fast",
    "unstructured_hi_res",
    "pymupdf",
    "pymupdf_extract_images",
    "pypdf",
    "pypdf_fallback",
    "ocr",
    "pymupdf_rapidocr",
    "rapidocr",
}


@dataclass(frozen=True)
class AppSettings:
    name: str
    log_level: str


@dataclass(frozen=True)
class ModelSettings:
    chat_model: str
    grader_model: str
    embedding_model: str


@dataclass(frozen=True)
class PineconeSettings:
    index_name: str
    namespace: str
    dimension: int
    metric: str
    cloud: str
    region: str


@dataclass(frozen=True)
class IngestionSettings:
    data_dir: Path
    chunk_strategy: str
    pdf_parser_preference: str
    parent_chunk_size: int
    child_chunk_size: int
    chunk_overlap: int


@dataclass(frozen=True)
class RetrievalSettings:
    top_k: int


@dataclass(frozen=True)
class SemanticCacheSettings:
    enabled: bool
    threshold: float
    max_entries: int
    redis_url: str
    key_prefix: str
    ttl_seconds: int


@dataclass(frozen=True)
class RuntimeSettings:
    max_retries: int


@dataclass(frozen=True)
class WebSearchSettings:
    enabled: bool
    max_results: int
    api_url: str
    timeout_seconds: float


@dataclass(frozen=True)
class Settings:
    app: AppSettings
    models: ModelSettings
    pinecone: PineconeSettings
    ingestion: IngestionSettings
    retrieval: RetrievalSettings
    semantic_cache: SemanticCacheSettings
    runtime: RuntimeSettings
    web_search: WebSearchSettings
    openai_api_key: str
    pinecone_api_key: str
    langsearch_api_key: str | None

    @classmethod
    def from_yaml(cls, path: str | Path = "config.yaml") -> "Settings":
        load_dotenv()
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

        openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
        pinecone_api_key = os.getenv("PINECONE_API_KEY", "").strip()
        langsearch_api_key = os.getenv("LANGSEARCH_API_KEY", "").strip() or None
        redis_url = resolve_redis_url(raw["cache"]["semantic"]["redis_url"])

        if not openai_api_key:
            raise ValueError("OPENAI_API_KEY is required in environment.")
        if not openai_api_key.startswith("sk-"):
            raise ValueError(
                "OPENAI_API_KEY looks invalid. It should start with 'sk-' (for example 'sk-proj-...')."
            )
        if not pinecone_api_key:
            raise ValueError("PINECONE_API_KEY is required in environment.")

        ingestion_chunk_strategy = _resolve_chunk_strategy(
            _env_or_default(raw["ingestion"]["chunk_strategy"], "INGESTION_CHUNK_STRATEGY", str)
        )
        ingestion_pdf_parser = _resolve_pdf_parser_preference(
            _env_or_default(
                raw["ingestion"].get("pdf_parser_preference", DEFAULT_PDF_PARSER_PREFERENCE),
                "INGESTION_PDF_PARSER_PREFERENCE",
                str,
            )
        )

        data_dir = Path(raw["ingestion"]["data_dir"])
        settings = cls(
            app=AppSettings(
                name=_env_or_default(raw["app"]["name"], "APP_NAME", str),
                log_level=_env_or_default(raw["app"]["log_level"], "APP_LOG_LEVEL", str),
            ),
            models=ModelSettings(
                chat_model=_env_or_default(raw["models"]["chat_model"], "MODELS_CHAT_MODEL", str),
                grader_model=_env_or_default(raw["models"]["grader_model"], "MODELS_GRADER_MODEL", str),
                embedding_model=_env_or_default(raw["models"]["embedding_model"], "MODELS_EMBEDDING_MODEL", str),
            ),
            pinecone=PineconeSettings(
                index_name=_env_or_default(raw["pinecone"]["index_name"], "PINECONE_INDEX_NAME", str),
                namespace=_env_or_default(raw["pinecone"]["namespace"], "PINECONE_NAMESPACE", str),
                dimension=_env_or_default(raw["pinecone"]["dimension"], "PINECONE_DIMENSION", int),
                metric=_env_or_default(raw["pinecone"]["metric"], "PINECONE_METRIC", str),
                cloud=_env_or_default(raw["pinecone"]["cloud"], "PINECONE_CLOUD", str),
                region=_env_or_default(raw["pinecone"]["region"], "PINECONE_REGION", str),
            ),
            ingestion=IngestionSettings(
                data_dir=Path(_env_or_default(str(data_dir), "INGESTION_DATA_DIR", str)),
                chunk_strategy=ingestion_chunk_strategy,
                pdf_parser_preference=ingestion_pdf_parser,
                parent_chunk_size=_env_or_default(raw["ingestion"]["parent_chunk_size"], "INGESTION_PARENT_CHUNK_SIZE", int),
                child_chunk_size=_env_or_default(raw["ingestion"]["child_chunk_size"], "INGESTION_CHILD_CHUNK_SIZE", int),
                chunk_overlap=_env_or_default(raw["ingestion"]["chunk_overlap"], "INGESTION_CHUNK_OVERLAP", int),
            ),
            retrieval=RetrievalSettings(
                top_k=_env_or_default(raw["retrieval"]["top_k"], "RETRIEVAL_TOP_K", int),
            ),
            semantic_cache=SemanticCacheSettings(
                enabled=_env_or_default(raw["cache"]["semantic"]["enabled"], "CACHE_SEMANTIC_ENABLED", _to_bool),
                threshold=_env_or_default(raw["cache"]["semantic"]["threshold"], "CACHE_SEMANTIC_THRESHOLD", float),
                max_entries=_env_or_default(raw["cache"]["semantic"]["max_entries"], "CACHE_SEMANTIC_MAX_ENTRIES", int),
                redis_url=redis_url,
                key_prefix=_env_or_default(raw["cache"]["semantic"]["key_prefix"], "CACHE_SEMANTIC_KEY_PREFIX", str),
                ttl_seconds=_env_or_default(raw["cache"]["semantic"]["ttl_seconds"], "CACHE_SEMANTIC_TTL_SECONDS", int),
            ),
            runtime=RuntimeSettings(
                max_retries=_env_or_default(raw["runtime"]["max_retries"], "RUNTIME_MAX_RETRIES", int),
            ),
            web_search=WebSearchSettings(
                enabled=_env_or_default(raw["web_search"]["enabled"], "WEB_SEARCH_ENABLED", _to_bool),
                max_results=_env_or_default(raw["web_search"]["max_results"], "WEB_SEARCH_MAX_RESULTS", int),
                api_url=_env_or_default(
                    raw["web_search"].get("api_url", "https://api.langsearch.com/v1/web-search"),
                    "WEB_SEARCH_API_URL",
                    str,
                ).strip(),
                timeout_seconds=_env_or_default(
                    raw["web_search"].get("timeout_seconds", 12.0),
                    "WEB_SEARCH_TIMEOUT_SECONDS",
                    float,
                ),
            ),
            openai_api_key=openai_api_key,
            pinecone_api_key=pinecone_api_key,
            langsearch_api_key=langsearch_api_key,
        )
        settings.ensure_paths()
        return settings

    def ensure_paths(self) -> None:
        self.ingestion.data_dir.mkdir(parents=True, exist_ok=True)


def resolve_redis_url(default_url: str) -> str:
    explicit_url = os.getenv("REDIS_URL", "").strip()
    if explicit_url:
        return explicit_url

    endpoint = os.getenv("REDIS_ENDPOINT", "").strip()
    username = os.getenv("REDIS_USERNAME", "").strip()
    password = os.getenv("REDIS_PASSWORD", "").strip()
    db = os.getenv("REDIS_DB", "0").strip() or "0"
    if endpoint and username and password:
        return f"redis://{username}:{password}@{endpoint}/{db}"

    return str(default_url).strip()


def _resolve_chunk_strategy(raw_value: str) -> str:
    normalized = (raw_value or "").strip().lower()
    if not normalized:
        return DEFAULT_CHUNK_STRATEGY
    if normalized in ALLOWED_CHUNK_STRATEGIES:
        return normalized
    raise ValueError(
        "Unsupported chunk strategy. "
        "Allowed value: hierarchical."
    )


def _resolve_pdf_parser_preference(raw_value: str) -> str:
    normalized = (raw_value or "").strip().lower()
    if not normalized:
        return DEFAULT_PDF_PARSER_PREFERENCE
    if normalized == "rapidocr":
        return "ocr"
    if normalized in ALLOWED_PDF_PARSERS:
        return normalized
    raise ValueError(
        "Unsupported pdf parser preference. "
        "Allowed values: unstructured | pymupdf | pypdf | ocr."
    )


T = TypeVar("T")


def _env_or_default(default: T, env_name: str, caster: Callable[[str], T] | Callable[[str], object]) -> T:
    raw_value = os.getenv(env_name, "").strip()
    if not raw_value:
        return default
    return caster(raw_value)  # type: ignore[return-value]


def _to_bool(raw_value: str) -> bool:
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {raw_value}")
