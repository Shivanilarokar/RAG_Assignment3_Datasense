from __future__ import annotations

import pytest
from langchain_core.documents import Document

from src.ingestion.chunker import chunk_documents_by_strategy


def test_hierarchical_chunking_links_parent_and_children() -> None:
    docs = [
        Document(
            page_content=("A " * 800) + ("B " * 800),
            metadata={"source": "sample.pdf"},
        )
    ]
    output = chunk_documents_by_strategy(
        documents=docs,
        strategy="hierarchical",
        parent_chunk_size=500,
        child_chunk_size=200,
        chunk_overlap=50,
    )

    assert output.strategy == "hierarchical"
    assert output.parent_documents
    assert output.chunk_documents
    assert all(parent.metadata.get("parent_id") for parent in output.parent_documents)
    assert all(parent.metadata.get("chunk_level") == "parent" for parent in output.parent_documents)
    assert all(chunk.metadata.get("parent_id") for chunk in output.chunk_documents)
    assert all(chunk.metadata.get("chunk_level") == "child" for chunk in output.chunk_documents)
    assert all(chunk.metadata.get("parent_text") for chunk in output.chunk_documents)


def test_chunker_rejects_non_hierarchical_strategy() -> None:
    docs = [Document(page_content="some content", metadata={"source": "sample.pdf"})]
    with pytest.raises(ValueError, match="Unsupported chunk strategy"):
        chunk_documents_by_strategy(
            documents=docs,
            strategy="unsupported",
            parent_chunk_size=500,
            child_chunk_size=200,
            chunk_overlap=50,
        )
