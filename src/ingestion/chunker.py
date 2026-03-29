from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Final

from langchain_core.documents import Document
from langchain_text_splitters.character import RecursiveCharacterTextSplitter

SUPPORTED_CHUNK_STRATEGIES: Final[set[str]] = {"hierarchical"}


@dataclass(frozen=True)
class ChunkingOutput:
    strategy: str
    parent_documents: list[Document]
    chunk_documents: list[Document]

    @property
    def chunk_count(self) -> int:
        return len(self.chunk_documents)


def chunk_documents_by_strategy(
    documents: list[Document],
    strategy: str,
    parent_chunk_size: int,
    child_chunk_size: int,
    chunk_overlap: int,
) -> ChunkingOutput:
    normalized = (strategy or "").strip().lower()
    if normalized == "hierarchical":
        parents, children = hierarchical_chunk_documents(
            documents=documents,
            parent_chunk_size=parent_chunk_size,
            child_chunk_size=child_chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return ChunkingOutput(
            strategy="hierarchical",
            parent_documents=parents,
            chunk_documents=children,
        )
    allowed = " | ".join(sorted(SUPPORTED_CHUNK_STRATEGIES))
    raise ValueError(f"Unsupported chunk strategy '{strategy}'. Allowed values: {allowed}.")


def hierarchical_chunk_documents(
    documents: list[Document],
    parent_chunk_size: int,
    child_chunk_size: int,
    chunk_overlap: int,
) -> tuple[list[Document], list[Document]]:
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=child_chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    parent_docs = parent_splitter.split_documents(documents)
    child_docs: list[Document] = []

    for parent_doc in parent_docs:
        parent_id = parent_doc.metadata.get("parent_id", str(uuid.uuid4()))
        parent_doc.metadata["parent_id"] = parent_id
        parent_doc.metadata["chunking_strategy"] = "hierarchical_parent"
        parent_doc.metadata["chunk_level"] = "parent"
        for child in child_splitter.split_documents([parent_doc]):
            child.metadata["parent_id"] = parent_id
            child.metadata["chunk_id"] = child.metadata.get("chunk_id", str(uuid.uuid4()))
            child.metadata["chunking_strategy"] = "hierarchical_child"
            child.metadata["chunk_level"] = "child"
            child.metadata["parent_text"] = parent_doc.page_content
            child_docs.append(child)

    return parent_docs, child_docs
