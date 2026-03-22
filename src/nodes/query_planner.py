from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from src.models import PlannedStep
from src.nodes.router import _deterministic_route_override

try:
    from langchain_core.language_models import BaseChatModel
except ModuleNotFoundError:  # pragma: no cover - optional at test time
    BaseChatModel = object  # type: ignore[assignment]


class _StepSchema(BaseModel):
    sub_query: str = Field(description="Atomic sub-question that can be answered independently.")
    route: Literal["llm_direct", "vectorstore", "tier2_multihop", "web_search"]
    reason: str


class _PlanSchema(BaseModel):
    decomposition_needed: bool
    synthesis_goal: str
    steps: list[_StepSchema] = Field(default_factory=list)


class QueryPlannerNode:
    def __init__(self, llm: BaseChatModel):
        self._planner = llm.with_structured_output(_PlanSchema)

    def plan(
        self,
        query: str,
        suggested_route: str,
        suggested_sub_queries: list[str],
    ) -> tuple[list[PlannedStep], str]:
        sub_queries_text = "\n".join(f"- {item}" for item in suggested_sub_queries) or "- none"
        result = self._planner.invoke(
            "Break user query into independent sub-questions when needed.\n"
            "For each step provide the best route among:\n"
            "- llm_direct\n"
            "- vectorstore\n"
            "- tier2_multihop\n"
            "- web_search\n"
            "Prefer <= 5 steps and avoid duplicates.\n"
            f"Original query: {query}\n"
            f"Suggested top-level route: {suggested_route}\n"
            f"Suggested sub-queries from router:\n{sub_queries_text}"
        )

        llm_steps = _normalize_llm_steps(result.steps)
        heuristic_steps = _heuristic_plan_steps(
            query=query,
            suggested_route=suggested_route,
            suggested_sub_queries=suggested_sub_queries,
        )
        needs_multi_step = _needs_multi_step(
            query=query,
            suggested_route=suggested_route,
            suggested_sub_queries=suggested_sub_queries,
        )

        if needs_multi_step and len(llm_steps) < 2 and len(heuristic_steps) >= 2:
            steps = heuristic_steps
        elif llm_steps:
            steps = llm_steps
        elif heuristic_steps:
            steps = heuristic_steps
        else:
            steps = [_fallback_single_step(query=query, suggested_route=suggested_route)]

        synthesis_goal = result.synthesis_goal.strip() if isinstance(result.synthesis_goal, str) else ""
        if not synthesis_goal:
            synthesis_goal = (
                "Resolve each sub-question, then combine the answers into one final response with citations."
                if len(steps) > 1
                else "Answer the user query directly with citations when available."
            )
        return steps, synthesis_goal


def _normalize_llm_steps(raw_steps: list[_StepSchema]) -> list[PlannedStep]:
    normalized: list[PlannedStep] = []
    seen: set[str] = set()
    for step in raw_steps:
        cleaned_query = step.sub_query.strip()
        if not cleaned_query:
            continue
        key = " ".join(cleaned_query.lower().split())
        if key in seen:
            continue
        seen.add(key)
        normalized.append(
            PlannedStep(
                sub_query=cleaned_query,
                route=step.route,
                reason=step.reason.strip() or "planner llm step",
            )
        )
    return normalized


def _needs_multi_step(
    *,
    query: str,
    suggested_route: str,
    suggested_sub_queries: list[str],
) -> bool:
    if suggested_route == "tier2_multihop":
        return True
    if len([item for item in suggested_sub_queries if item.strip()]) > 1:
        return True
    return _looks_compound_query(query)


def _heuristic_plan_steps(
    *,
    query: str,
    suggested_route: str,
    suggested_sub_queries: list[str],
) -> list[PlannedStep]:
    candidate_sub_queries = [item.strip() for item in suggested_sub_queries if item and item.strip()]
    if len(candidate_sub_queries) < 2:
        candidate_sub_queries = _split_compound_query(query)
    candidate_sub_queries = _expand_enumeration_steps(candidate_sub_queries)
    candidate_sub_queries = _attach_source_context(query=query, sub_queries=candidate_sub_queries)
    candidate_sub_queries = _dedupe_sub_queries(candidate_sub_queries)

    if not candidate_sub_queries:
        return []

    if len(candidate_sub_queries) == 1 and _needs_multi_step(
        query=query,
        suggested_route=suggested_route,
        suggested_sub_queries=suggested_sub_queries,
    ):
        # Keep one fallback step, but force a retrieval-oriented route for tier2 asks.
        return [
            PlannedStep(
                sub_query=candidate_sub_queries[0],
                route=_route_for_heuristic_step(
                    sub_query=candidate_sub_queries[0],
                    fallback_route=suggested_route,
                ),
                reason="heuristic fallback single-step plan",
            )
        ]

    return [
        PlannedStep(
            sub_query=sub_query,
            route=_route_for_heuristic_step(sub_query=sub_query, fallback_route=suggested_route),
            reason="heuristic decomposition from compound query",
        )
        for sub_query in candidate_sub_queries
    ]


def _fallback_single_step(*, query: str, suggested_route: str) -> PlannedStep:
    return PlannedStep(
        sub_query=query,
        route=_route_for_heuristic_step(sub_query=query, fallback_route=suggested_route),
        reason="fallback single step",
    )


def _split_compound_query(query: str) -> list[str]:
    normalized = " ".join(query.strip().split())
    if not normalized:
        return []

    question_segments = [part.strip(" ?.") for part in normalized.split("?") if part.strip(" ?.")]
    if len(question_segments) > 1:
        return question_segments

    separators = re.compile(
        r"\b(?:and then|then|also|plus|after that|next|finally)\b|;",
        flags=re.IGNORECASE,
    )
    rough_parts = [part.strip(" ,.") for part in separators.split(normalized) if part.strip(" ,.")]
    if len(rough_parts) > 1:
        return rough_parts

    return [normalized]


def _expand_enumeration_steps(parts: list[str]) -> list[str]:
    expanded: list[str] = []
    for part in parts:
        maybe_expanded = _expand_single_enumeration(part)
        if maybe_expanded:
            expanded.extend(maybe_expanded)
        else:
            expanded.append(part)
    return expanded


def _expand_single_enumeration(part: str) -> list[str]:
    pattern = re.compile(r"^(?P<verb>explain|define|describe|summarize)\s+(?P<body>.+)$", re.IGNORECASE)
    match = pattern.match(part.strip())
    if not match:
        return []

    body = match.group("body").strip(" .")
    if "," not in body:
        return []

    body_for_split = re.sub(r"\s+and\s+", ", ", body, flags=re.IGNORECASE)
    items = [item.strip(" ,.") for item in body_for_split.split(",") if item.strip(" ,.")]
    if len(items) < 2 or len(items) > 6:
        return []

    verb = match.group("verb").lower()
    return [f"{verb.capitalize()} {item}" for item in items]


def _attach_source_context(*, query: str, sub_queries: list[str]) -> list[str]:
    sources = _extract_pdf_sources(query)
    if not sources or not sub_queries:
        return sub_queries

    prefix = (
        f"According to {sources[0]}, "
        if len(sources) == 1
        else f"Using {', '.join(sources)}, "
    )
    contextualized: list[str] = []
    for sub_query in sub_queries:
        lowered = sub_query.lower()
        if ".pdf" in lowered or lowered.startswith(("according to ", "using ")):
            contextualized.append(sub_query)
            continue
        contextualized.append(f"{prefix}{sub_query}")
    return contextualized


def _extract_pdf_sources(query: str) -> list[str]:
    found = re.findall(r"([A-Za-z0-9_\-./\\]+\.pdf)", query, flags=re.IGNORECASE)
    seen: set[str] = set()
    ordered: list[str] = []
    for item in found:
        cleaned = item.strip(" \t\r\n\"'`.,;:()[]{}")
        key = cleaned.lower()
        if not cleaned or key in seen:
            continue
        seen.add(key)
        ordered.append(cleaned)
    return ordered


def _dedupe_sub_queries(sub_queries: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for sub_query in sub_queries:
        normalized = " ".join(sub_query.lower().split())
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(sub_query.strip())
    return deduped


def _route_for_heuristic_step(
    *,
    sub_query: str,
    fallback_route: str,
) -> Literal["llm_direct", "vectorstore", "tier2_multihop", "web_search"]:
    forced = _deterministic_route_override(sub_query)
    if forced is not None:
        return forced

    if fallback_route in {"llm_direct", "vectorstore", "tier2_multihop", "web_search"}:
        fallback: Literal["llm_direct", "vectorstore", "tier2_multihop", "web_search"] = fallback_route  # type: ignore[assignment]
    else:
        fallback = "vectorstore"

    if fallback == "tier2_multihop" and not _looks_compound_query(sub_query):
        return "vectorstore"
    return fallback


def _looks_compound_query(query: str) -> bool:
    normalized = " ".join(query.strip().lower().split())
    if not normalized:
        return False
    if normalized.count("?") > 1:
        return True
    if re.search(r"\b(and then|then|also|plus|after that|next|finally)\b", normalized):
        return True
    if ";" in normalized:
        return True
    if re.search(r"\b(compare|contrast|synthesize|combine|recommend)\b", normalized):
        return True
    return False
