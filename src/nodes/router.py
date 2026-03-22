from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from src.models import RouteDecision

try:
    from langchain_core.language_models import BaseChatModel
except ModuleNotFoundError:  # pragma: no cover - optional at test time
    BaseChatModel = object  # type: ignore[assignment]


class _RouteSchema(BaseModel):
    route: Literal["llm_direct", "vectorstore", "tier2_multihop", "web_search"] = Field(
        description="Routing destination for this query."
    )
    reason: str = Field(description="Short reason for route selection.")
    confidence: float = Field(ge=0.0, le=1.0)
    sub_queries: list[str] = Field(
        default_factory=list,
        description=(
            "Atomic sub-questions when the query has multiple asks."
            " Prefer non-empty for tier2_multihop."
        ),
    )


class QueryRouterNode:
    def __init__(self, llm: BaseChatModel):
        self._router = llm.with_structured_output(_RouteSchema)

    def route(self, query: str) -> RouteDecision:
        normalized_query = " ".join(query.strip().split())
        lowered_query = normalized_query.lower()
        prompt = (
            "You are a production routing controller for an agentic RAG pipeline.\n"
            "Choose exactly one route based on user intent.\n\n"
            "Available tools and route mapping:\n"
            "- llm_direct_tool -> route=llm_direct (math, trivial general knowledge, no retrieval needed)\n"
            "- vectorstore_tool -> route=vectorstore (single-hop retrieval from internal documents)\n"
            "- multihop_retrieval_tool -> route=tier2_multihop (multi-part questions, compare/synthesize across sources)\n"
            "- web_search_tool -> route=web_search (latest/current/live external information)\n\n"
            "Policy:\n"
            "1) If query explicitly references internal docs/PDFs, prefer vectorstore or tier2_multihop.\n"
            "2) If query is clearly external and time-sensitive, choose web_search.\n"
            "3) If query has multiple asks, return atomic sub_queries in execution order.\n"
            "4) If unsure, prefer vectorstore over web_search.\n\n"
            f"User query: {normalized_query}"
        )
        output = self._router.invoke(prompt)
        llm_sub_queries = _normalize_sub_queries(output.sub_queries)
        heuristic_sub_queries = _heuristic_sub_queries(normalized_query)
        sub_queries = llm_sub_queries
        if len(sub_queries) < 2 and len(heuristic_sub_queries) > 1:
            sub_queries = heuristic_sub_queries

        route = output.route
        reason = output.reason
        confidence = float(output.confidence)
        deterministic_route = _deterministic_route_override(normalized_query)
        if _should_apply_deterministic_fallback(
            deterministic_route=deterministic_route,
            llm_route=route,
            llm_confidence=confidence,
            lowered_query=lowered_query,
        ):
            route = deterministic_route  # type: ignore[assignment]
            reason = (
                "LLM route refined by deterministic fallback for explicit intent: "
                f"{deterministic_route}. Original reason: {output.reason}"
            )
            confidence = max(confidence, 0.90)

        if len(sub_queries) > 1 and route != "web_search":
            route = "tier2_multihop"
            reason = (
                f"{reason} | Promoted to tier2_multihop because multiple sub-queries were detected."
            )
            confidence = max(confidence, 0.90)

        return RouteDecision(
            route=route,
            reason=reason,
            confidence=confidence,
            sub_queries=sub_queries,
        )


def _normalize_sub_queries(items: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for item in items or []:
        cleaned = item.strip()
        if not cleaned:
            continue
        lowered = cleaned.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        deduped.append(cleaned)
    return deduped


def _heuristic_sub_queries(query: str) -> list[str]:
    normalized = " ".join(query.strip().split())
    if not normalized:
        return []

    # Prefer explicit question boundaries first.
    explicit_questions = [part.strip(" ?.") for part in normalized.split("?") if part.strip(" ?.")]
    if len(explicit_questions) > 1:
        return explicit_questions

    # Fallback split for connected asks in one sentence.
    parts = re.split(r"\b(?:and then|then|also|plus|;)\b", normalized, flags=re.IGNORECASE)
    cleaned = [part.strip(" ,.") for part in parts if part.strip(" ,.")]
    if len(cleaned) > 1:
        return cleaned
    return []


def _deterministic_route_override(
    query: str,
) -> Literal["llm_direct", "vectorstore", "tier2_multihop", "web_search"] | None:
    normalized = " ".join(query.strip().split())
    lowered = normalized.lower()
    if not lowered:
        return None

    # Explicit internet intent should go to web search.
    if _has_explicit_web_intent(lowered):
        return "web_search"

    # Multi-hop intent should be explicit for decomposition/synthesis asks.
    if _has_multihop_intent(lowered):
        return "tier2_multihop"

    # If user explicitly references local documents/PDFs, force vectorstore.
    if _has_explicit_internal_source_reference(lowered):
        return "vectorstore"

    # Simple arithmetic and universally-known short facts can be direct.
    if _is_simple_llm_direct_query(lowered):
        return "llm_direct"
    return None


def _has_explicit_internal_source_reference(lowered_query: str) -> bool:
    if ".pdf" in lowered_query:
        return True
    patterns = (
        r"\baccording to\b.{0,80}\b(pdf|document|file|guide|manual|report)\b",
        r"\bfrom\b.{0,80}\b(pdf|document|file|guide|manual|report)\b",
        r"\bin\b.{0,80}\b(pdf|document|file|guide|manual|report)\b",
        r"\b(corpus|knowledge base|kb)\b",
    )
    return any(re.search(pattern, lowered_query) for pattern in patterns)


def _has_explicit_web_intent(lowered_query: str) -> bool:
    web_patterns = (
        r"\b(search|look up|find)\b.{0,40}\b(web|internet|online)\b",
        r"\b(latest|today|this week|current|breaking|live)\b.{0,40}\b(news|updates|headlines|price|weather|score)\b",
    )
    return any(re.search(pattern, lowered_query) for pattern in web_patterns)


def _is_simple_llm_direct_query(lowered_query: str) -> bool:
    if re.fullmatch(r"[0-9+\-*/().\s=?]+", lowered_query):
        return True
    direct_patterns = (
        r"^\s*what is [0-9+\-*/().\s]+\??\s*$",
        r"^\s*who are you\??\s*$",
    )
    return any(re.search(pattern, lowered_query) for pattern in direct_patterns)


def _has_multihop_intent(lowered_query: str) -> bool:
    source_refs = re.findall(r"[a-z0-9_\-./\\]+\.pdf", lowered_query, flags=re.IGNORECASE)
    if len(source_refs) >= 2:
        return True

    patterns = (
        r"\b(compare|contrast|synthesize|combine|trade[- ]?off|recommend execution order)\b",
        r"\b(and then|then|also)\b",
        r"\bboth\b",
    )
    if any(re.search(pattern, lowered_query) for pattern in patterns):
        # avoid over-triggering for trivial arithmetic conjunctions
        if re.fullmatch(r"[0-9+\-*/().\s=?and]+", lowered_query):
            return False
        return True
    return False


def _should_apply_deterministic_fallback(
    *,
    deterministic_route: Literal["llm_direct", "vectorstore", "tier2_multihop", "web_search"] | None,
    llm_route: Literal["llm_direct", "vectorstore", "tier2_multihop", "web_search"],
    llm_confidence: float,
    lowered_query: str,
) -> bool:
    if deterministic_route is None:
        return False
    if llm_route == deterministic_route:
        return False
    if llm_confidence < 0.60:
        return True
    if deterministic_route == "web_search" and _has_explicit_web_intent(lowered_query):
        return True
    if deterministic_route == "vectorstore" and _has_explicit_internal_source_reference(lowered_query):
        return True
    if deterministic_route == "tier2_multihop" and _has_multihop_intent(lowered_query):
        return True
    return False
