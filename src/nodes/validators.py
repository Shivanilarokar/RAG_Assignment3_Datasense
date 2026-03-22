from __future__ import annotations

from typing import Literal

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from src.models import DocumentChunk, ValidationDecision


class _HallucinationSchema(BaseModel):
    grounded: Literal["yes", "no"]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


class _QualitySchema(BaseModel):
    useful: Literal["yes", "no"]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


class HallucinationValidatorNode:
    def __init__(self, llm: BaseChatModel):
        self._checker = llm.with_structured_output(_HallucinationSchema)

    def validate(self, answer: str, chunks: list[DocumentChunk]) -> ValidationDecision:
        evidence = "\n".join(
            f"- {chunk.source}: {chunk.text[:300].replace(chr(10), ' ')}" for chunk in chunks
        )
        out = self._checker.invoke(
            "Decide if the answer is grounded in the provided evidence.\n"
            f"Evidence:\n{evidence}\n\n"
            f"Answer:\n{answer}"
        )
        return ValidationDecision(
            passed=out.grounded == "yes",
            confidence=float(out.confidence),
            reason=out.reason,
        )


class QualityValidatorNode:
    def __init__(self, llm: BaseChatModel):
        self._checker = llm.with_structured_output(_QualitySchema)

    def validate(self, query: str, answer: str) -> ValidationDecision:
        out = self._checker.invoke(
            "Decide if the answer is useful and directly addresses the question.\n"
            f"Question: {query}\n"
            f"Answer: {answer}"
        )
        return ValidationDecision(
            passed=out.useful == "yes",
            confidence=float(out.confidence),
            reason=out.reason,
        )

