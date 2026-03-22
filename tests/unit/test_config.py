from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4


from src.config import Settings, resolve_redis_url


def _make_local_tmp_dir() -> Path:
    temp_root = Path("tests") / "_tmp_runtime"
    temp_root.mkdir(parents=True, exist_ok=True)
    case_dir = temp_root / uuid4().hex
    case_dir.mkdir(parents=True, exist_ok=True)
    return case_dir


def test_settings_env_overrides_yaml_values(monkeypatch) -> None:
    tmp_path = _make_local_tmp_dir()
    try:
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
        """
app:
  name: base-app
  log_level: INFO
models:
  chat_model: gpt-4.1-mini
  grader_model: gpt-4.1-mini
  embedding_model: text-embedding-3-large
pinecone:
  index_name: base-index
  namespace: default
  dimension: 3072
  metric: cosine
  cloud: aws
  region: us-east-1
ingestion:
  data_dir: data
  chunk_strategy: hierarchical
  pdf_parser_preference: unstructured
  parent_chunk_size: 1000
  child_chunk_size: 400
  chunk_overlap: 50
retrieval:
  top_k: 8
cache:
  semantic:
    enabled: true
    threshold: 0.92
    max_entries: 500
    redis_url: redis://localhost:6379/0
    key_prefix: agentic_rag:semantic
    ttl_seconds: 3600
runtime:
  max_retries: 3
web_search:
  enabled: true
  max_results: 5
  api_url: https://api.langsearch.com/v1/web-search
  timeout_seconds: 12.0
""".strip(),
            encoding="utf-8",
        )

        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("PINECONE_API_KEY", "pc-test")
        monkeypatch.setenv("APP_NAME", "env-app")
        monkeypatch.setenv("INGESTION_CHUNK_STRATEGY", "hierarchical")
        monkeypatch.setenv("INGESTION_PDF_PARSER_PREFERENCE", "unstructured")
        monkeypatch.setenv("WEB_SEARCH_MAX_RESULTS", "9")

        settings = Settings.from_yaml(config_file)

        assert settings.app.name == "env-app"
        assert settings.ingestion.chunk_strategy == "hierarchical"
        assert settings.ingestion.pdf_parser_preference == "unstructured"
        assert settings.web_search.max_results == 9
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


def test_resolve_redis_url_uses_split_env_vars(monkeypatch) -> None:
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.setenv("REDIS_ENDPOINT", "redis.example.com:16379")
    monkeypatch.setenv("REDIS_USERNAME", "default")
    monkeypatch.setenv("REDIS_PASSWORD", "secret")
    monkeypatch.setenv("REDIS_DB", "4")

    resolved = resolve_redis_url("redis://localhost:6379/0")
    assert resolved == "redis://default:secret@redis.example.com:16379/4"
