from __future__ import annotations

import re
from typing import Iterable

from langchain_core.documents import Document

from src.ingestion.indexer import PineconeIndexer
from src.models import DocumentChunk


class RetrieverNode:
    def __init__(self, indexer: PineconeIndexer):
        self._indexer = indexer

    def retrieve(self, query: str, top_k: int) -> list[DocumentChunk]:
        source_hints = _extract_source_hints(query)
        if source_hints:
            return self._retrieve_with_source_hints(
                query=query,
                top_k=top_k,
                source_hints=source_hints,
            )

        matches = self._indexer.similarity_search(query=query, top_k=top_k)
        chunks = [
            _doc_to_chunk(doc=doc, score=float(score), fallback_idx=idx)
            for idx, (doc, score) in enumerate(matches)
        ]
        return _enrich_child_chunks_with_parent_context(chunks[:top_k], max_items=top_k * 2)

    def retrieve_multi_hop(self, sub_queries: list[str], top_k: int) -> list[DocumentChunk]:
        source_hints = _extract_source_hints(" ".join(sub_queries))
        merged: dict[str, DocumentChunk] = {}
        per_hop = max(2, top_k // max(1, len(sub_queries)))
        for query in sub_queries:
            candidate_chunks = (
                self._retrieve_with_source_hints(query=query, top_k=per_hop, source_hints=source_hints)
                if source_hints
                else self.retrieve(query=query, top_k=per_hop)
            )
            for chunk in candidate_chunks[:per_hop]:
                current = merged.get(chunk.chunk_id)
                if current is None or chunk.score > current.score:
                    merged[chunk.chunk_id] = chunk
        ranked = sorted(merged.values(), key=lambda item: item.score, reverse=True)
        return _enrich_child_chunks_with_parent_context(ranked[:top_k], max_items=top_k * 2)

    def _retrieve_with_source_hints(
        self,
        *,
        query: str,
        top_k: int,
        source_hints: set[str],
    ) -> list[DocumentChunk]:
        if not source_hints:
            return self.retrieve(query=query, top_k=top_k)

        # Primary path: metadata-filtered retrieval per source key.
        per_source = max(1, top_k // max(1, len(source_hints)))
        merged: dict[str, DocumentChunk] = {}
        for source_key in sorted(source_hints):
            matches = self._indexer.similarity_search(
                query=query,
                top_k=max(2, per_source * 3),
                metadata_filter={"source_file_key": {"$eq": source_key}},
            )
            source_chunks = [
                _doc_to_chunk(doc=doc, score=float(score), fallback_idx=idx)
                for idx, (doc, score) in enumerate(matches)
            ]
            for chunk in source_chunks[: max(1, per_source)]:
                current = merged.get(chunk.chunk_id)
                if current is None or chunk.score > current.score:
                    merged[chunk.chunk_id] = chunk

        ranked = sorted(merged.values(), key=lambda item: item.score, reverse=True)
        if ranked:
            return _enrich_child_chunks_with_parent_context(ranked[:top_k], max_items=top_k * 2)

        # Compatibility fallback for old indexes that do not have source_file_key metadata.
        fallback_matches = self._indexer.similarity_search(
            query=query,
            top_k=max(top_k * 8, 20),
        )
        fallback_chunks = [
            _doc_to_chunk(doc=doc, score=float(score), fallback_idx=idx)
            for idx, (doc, score) in enumerate(fallback_matches)
        ]
        filtered = _filter_chunks_by_source_hints(chunks=fallback_chunks, source_hints=source_hints)
        return _enrich_child_chunks_with_parent_context(filtered[:top_k], max_items=top_k * 2)


def _doc_to_chunk(doc: Document, score: float, fallback_idx: int) -> DocumentChunk:
    metadata = dict(doc.metadata)
    source = str(metadata.get("source", "unknown"))
    chunk_id = str(metadata.get("chunk_id", f"chunk-{fallback_idx:06d}"))
    return DocumentChunk(
        chunk_id=chunk_id,
        text=doc.page_content,
        source=source,
        score=score,
        metadata=metadata,
    )


def _extract_source_hints(text: str) -> set[str]:
    hints: set[str] = set()
    patterns = (
        r"([A-Za-z0-9_\-./\\]+\.pdf)",
        r"\"([^\"]+\.pdf)\"",
        r"'([^']+\.pdf)'",
    )
    for pattern in patterns:
        for raw in re.findall(pattern, text, flags=re.IGNORECASE):
            candidate = raw.strip(" \t\r\n\"'`.,;:()[]{}")
            if not candidate:
                continue
            hints.add(_canonical_doc_name(_basename(candidate)))
    return {hint for hint in hints if hint}


def _filter_chunks_by_source_hints(
    chunks: Iterable[DocumentChunk],
    source_hints: set[str],
) -> list[DocumentChunk]:
    if not source_hints:
        return list(chunks)
    matched: list[DocumentChunk] = []
    for chunk in chunks:
        source_key = _canonical_doc_name(_basename(chunk.source))
        if source_key in source_hints:
            matched.append(chunk)
    return matched


def _basename(path_like: str) -> str:
    normalized = str(path_like).replace("\\", "/")
    return normalized.split("/")[-1].strip().lower()


def _canonical_doc_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _enrich_child_chunks_with_parent_context(
    chunks: list[DocumentChunk],
    max_items: int,
) -> list[DocumentChunk]:
    if not chunks:
        return []

    parent_context_chunks: list[DocumentChunk] = []
    seen_parent_ids: set[str] = set()
    for chunk in chunks:
        parent_id = str(chunk.metadata.get("parent_id", "")).strip()
        parent_text = str(chunk.metadata.get("parent_text", "")).strip()
        if not parent_id or not parent_text or parent_id in seen_parent_ids:
            continue
        seen_parent_ids.add(parent_id)
        parent_context_chunks.append(
            DocumentChunk(
                chunk_id=f"parent-{parent_id}",
                text=parent_text,
                source=chunk.source,
                score=chunk.score,
                metadata={
                    **chunk.metadata,
                    "chunk_level": "parent_context",
                    "derived_from_child": chunk.chunk_id,
                },
            )
        )

    if not parent_context_chunks:
        return chunks

    combined = [*parent_context_chunks, *chunks]
    deduped: list[DocumentChunk] = []
    seen_chunk_ids: set[str] = set()
    for item in combined:
        if item.chunk_id in seen_chunk_ids:
            continue
        seen_chunk_ids.add(item.chunk_id)
        deduped.append(item)
        if len(deduped) >= max_items:
            break
    return deduped
