from __future__ import annotations

import logging
import time
from typing import Any

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from src.config import Settings

try:
    from pinecone import Pinecone, ServerlessSpec
    from pinecone.core.openapi.shared.exceptions import NotFoundException
except Exception as exc:  # pragma: no cover - dependency specific
    Pinecone = None  # type: ignore[assignment]
    ServerlessSpec = None  # type: ignore[assignment]
    NotFoundException = None  # type: ignore[assignment]
    _PINECONE_IMPORT_ERROR: Exception | None = exc
else:
    _PINECONE_IMPORT_ERROR = None

try:
    from langchain_pinecone import PineconeVectorStore
except Exception:
    try:
        from langchain_pinecone import Pinecone as PineconeVectorStore  # type: ignore[assignment]
    except Exception as exc:  # pragma: no cover - dependency specific
        PineconeVectorStore = None  # type: ignore[assignment]
        _LC_PINECONE_IMPORT_ERROR: Exception | None = exc
    else:
        _LC_PINECONE_IMPORT_ERROR = None
else:
    _LC_PINECONE_IMPORT_ERROR = None

LOGGER = logging.getLogger(__name__)


class PineconeIndexer:
    """Single Pinecone integration layer for ingestion and retrieval."""

    def __init__(self, settings: Settings, namespace: str | None = None):
        _ensure_pinecone_dependencies()

        self.settings = settings
        self.namespace = namespace or settings.pinecone.namespace
        self.pc = Pinecone(api_key=settings.pinecone_api_key)  # type: ignore[misc]
        self.embeddings = OpenAIEmbeddings(
            model=settings.models.embedding_model,
            api_key=settings.openai_api_key,
        )

        self._ensure_index()
        self.index = self.pc.Index(self.settings.pinecone.index_name)
        self.vector_store = PineconeVectorStore.from_existing_index(  # type: ignore[union-attr]
            index_name=settings.pinecone.index_name,
            embedding=self.embeddings,
            namespace=self.namespace,
            text_key="text",
        )

    def upsert_documents(self, documents: list[Document]) -> int:
        if not documents:
            return 0
        self.vector_store.add_documents(documents)
        return len(documents)

    def clear_namespace(self) -> None:
        try:
            self.index.delete(
                delete_all=True,
                namespace=self.namespace,
            )
        except Exception as exc:
            # Pinecone returns 404 if the namespace has never been created; treat as benign.
            if NotFoundException is not None and isinstance(exc, NotFoundException):
                LOGGER.info("Namespace '%s' did not exist; continuing.", self.namespace)
                return
            raise

    def similarity_search(
        self,
        query: str,
        top_k: int,
        metadata_filter: dict[str, object] | None = None,
    ) -> list[tuple[Document, float]]:
        if metadata_filter:
            return self.vector_store.similarity_search_with_relevance_scores(
                query,
                k=top_k,
                filter=metadata_filter,
            )
        return self.vector_store.similarity_search_with_relevance_scores(query, k=top_k)

    def _ensure_index(self) -> None:
        name = self.settings.pinecone.index_name
        existing_names = _list_index_names(self.pc.list_indexes())
        if name not in existing_names:
            LOGGER.info(
                "Creating Pinecone index '%s' (dim=%d, metric=%s, cloud=%s, region=%s)",
                name,
                self.settings.pinecone.dimension,
                self.settings.pinecone.metric,
                self.settings.pinecone.cloud,
                self.settings.pinecone.region,
            )
            self.pc.create_index(
                name=name,
                dimension=self.settings.pinecone.dimension,
                metric=self.settings.pinecone.metric,
                spec=ServerlessSpec(  # type: ignore[misc]
                    cloud=self.settings.pinecone.cloud,
                    region=self.settings.pinecone.region,
                ),
            )

        self._wait_until_ready(name)
        self._validate_index_schema(name)

    def _wait_until_ready(self, name: str, timeout_seconds: int = 180, poll_seconds: float = 2.0) -> None:
        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            description = self.pc.describe_index(name)
            status = _get_attr_or_key(description, "status")
            ready = False
            if isinstance(status, dict):
                ready = bool(status.get("ready"))
            elif status is not None and hasattr(status, "ready"):
                ready = bool(getattr(status, "ready", False))
            if ready:
                return
            time.sleep(poll_seconds)
        raise TimeoutError(
            f"Pinecone index '{name}' was not ready after {timeout_seconds} seconds. "
            "Check Pinecone console or increase timeout."
        )

    def _validate_index_schema(self, name: str) -> None:
        description = self.pc.describe_index(name)
        existing_dimension = _get_attr_or_key(description, "dimension")
        if existing_dimension and int(existing_dimension) != int(self.settings.pinecone.dimension):
            raise RuntimeError(
                f"Pinecone index '{name}' dimension={existing_dimension} does not match "
                f"configured dimension={self.settings.pinecone.dimension}. "
                "Recreate the index or update config to match."
            )

        existing_metric = str(_get_attr_or_key(description, "metric") or "").lower()
        expected_metric = str(self.settings.pinecone.metric).lower()
        if existing_metric and existing_metric != expected_metric:
            LOGGER.warning(
                "Pinecone index '%s' uses metric '%s' (config '%s'). Retrieval will continue, "
                "but consider aligning metrics to avoid quality issues.",
                name,
                existing_metric,
                expected_metric,
            )


def _ensure_pinecone_dependencies() -> None:
    if Pinecone is None or ServerlessSpec is None:
        raise RuntimeError(
            "Pinecone SDK import failed.\n"
            "Fix with:\n"
            "  uv pip uninstall pinecone langchain-pinecone\n"
            "  uv pip install \"pinecone==5.4.2\" \"langchain-pinecone==0.0.1\""
        ) from _PINECONE_IMPORT_ERROR
    if PineconeVectorStore is None:
        raise RuntimeError(
            "langchain-pinecone import failed.\n"
            "Fix with:\n"
            "  uv pip uninstall pinecone langchain-pinecone\n"
            "  uv pip install \"pinecone==5.4.2\" \"langchain-pinecone==0.0.1\""
        ) from _LC_PINECONE_IMPORT_ERROR


def _list_index_names(indexes: Any) -> set[str]:
    names: set[str] = set()
    if isinstance(indexes, dict):
        for item in indexes.get("indexes", []):
            if isinstance(item, dict) and "name" in item:
                names.add(str(item["name"]))
        return names

    if hasattr(indexes, "indexes"):
        for item in indexes.indexes:
            if hasattr(item, "name"):
                names.add(str(item.name))
            elif isinstance(item, dict) and "name" in item:
                names.add(str(item["name"]))
        return names

    if isinstance(indexes, list):
        for item in indexes:
            if hasattr(item, "name"):
                names.add(str(item.name))
            elif isinstance(item, dict) and "name" in item:
                names.add(str(item["name"]))
            else:
                names.add(str(item))
    return names


def _get_attr_or_key(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    if hasattr(obj, key):
        return getattr(obj, key)
    return None
