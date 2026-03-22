from __future__ import annotations

from typing import Literal

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from src.models import DocumentChunk, DocumentGrade


class _DocGradeSchema(BaseModel):
    relevant: Literal["yes", "no"] = Field(description="Is this chunk relevant for the query?")
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(description="Short explanation.")


class DocumentGraderNode:
    def __init__(self, llm: BaseChatModel):
        self._grader = llm.with_structured_output(_DocGradeSchema)

    def grade(
        self, query: str, chunks: list[DocumentChunk]
    ) -> tuple[list[DocumentChunk], list[DocumentGrade]]:
        relevant_chunks: list[DocumentChunk] = []
        grades: list[DocumentGrade] = []

        for chunk in chunks:
            output = self._grader.invoke(
                "Assess document relevance.\n"
                f"Query: {query}\n"
                f"Source: {chunk.source}\n"
                f"Chunk: {chunk.text[:1600]}"
            )
            is_relevant = output.relevant == "yes"
            grade = DocumentGrade(
                chunk_id=chunk.chunk_id,
                relevant=is_relevant,
                confidence=float(output.confidence),
                reason=output.reason,
            )
            grades.append(grade)
            if is_relevant:
                relevant_chunks.append(chunk)

        return relevant_chunks, grades

