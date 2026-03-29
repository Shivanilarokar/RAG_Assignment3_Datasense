from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


# Route emitted by router nodes.
RouteName = Literal["llm_direct", "vectorstore", "multihop", "web_search"]
# Final pipeline route includes runtime terminal states such as cache hits.
FinalRouteName = RouteName | Literal["cache_hit"]


@dataclass(frozen=True)
class RouteDecision:
    route: RouteName
    reason: str
    confidence: float
    sub_queries: list[str] = field(default_factory=list)

@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    text: str
    source: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DocumentGrade:
    chunk_id: str
    relevant: bool
    confidence: float
    reason: str


@dataclass(frozen=True)
class ValidationDecision:
    passed: bool
    confidence: float
    reason: str


@dataclass(frozen=True)
class CacheHit:
    answer: str
    citations: list[str]
    similarity: float


@dataclass(frozen=True)
class PipelineResult:
    query: str
    route: FinalRouteName
    answer: str
    citations: list[str]
    retrieval_contexts: list[str]
    retries: int
    from_cache: bool
    cache_similarity: float | None
    hallucination_pass: bool
    quality_pass: bool
