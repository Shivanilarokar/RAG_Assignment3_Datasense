from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal, TypedDict

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import END, START, StateGraph

from src.caching.semantic_cache import RedisCacheConfig, RedisSemanticCache
from src.ingestion.indexer import PineconeIndexer
from src.nodes.doc_grader import DocumentGraderNode
from src.nodes.fallback import FallbackNode
from src.nodes.generator import GeneratorNode
from src.nodes.query_planner import QueryPlannerNode
from src.nodes.query_rewriter import QueryRewriterNode
from src.nodes.retriever import RetrieverNode
from src.nodes.router import QueryRouterNode, _deterministic_route_override
from src.nodes.validators import HallucinationValidatorNode, QualityValidatorNode

from src.models import DocumentChunk, FinalRouteName, PipelineResult, PlannedStep, StepResult

if TYPE_CHECKING:  # pragma: no cover - type-only import
    from src.config import Settings


class AgentState(TypedDict, total=False):
    query: str
    retrieval_query: str
    route: FinalRouteName
    route_reason: str
    route_confidence: float
    sub_queries: list[str]
    planned_steps: list[PlannedStep]
    step_results: list[StepResult]
    synthesis_goal: str
    retries: int
    max_retries: int
    from_cache: bool
    cache_similarity: float
    documents: list[DocumentChunk]
    relevant_documents: list[DocumentChunk]
    answer: str
    citations: list[str]
    hallucination_pass: bool
    quality_pass: bool
    skip_self_checks: bool
    last_failure_reason: str
    needs_fallback: bool
    internal_only: bool


class AgenticRAGGraph:
    def __init__(self, settings: "Settings"):
        self.settings = settings

        chat_llm = ChatOpenAI(
            model=settings.models.chat_model,
            temperature=0.0,
            api_key=settings.openai_api_key,
        )
        grader_llm = ChatOpenAI(
            model=settings.models.grader_model,
            temperature=0.0,
            api_key=settings.openai_api_key,
        )
        embeddings = OpenAIEmbeddings(
            model=settings.models.embedding_model,
            api_key=settings.openai_api_key,
        )

        self.indexer = PineconeIndexer(settings)
        self.semantic_cache = RedisSemanticCache(
            config=RedisCacheConfig(
                redis_url=settings.semantic_cache.redis_url,
                key_prefix=settings.semantic_cache.key_prefix,
                threshold=settings.semantic_cache.threshold,
                max_entries=settings.semantic_cache.max_entries,
                ttl_seconds=settings.semantic_cache.ttl_seconds,
            ),
            embedding_client=embeddings,
        )
        self.router = QueryRouterNode(grader_llm)
        self.planner = QueryPlannerNode(grader_llm)
        self.retriever = RetrieverNode(self.indexer)
        self.doc_grader = DocumentGraderNode(grader_llm)
        self.rewriter = QueryRewriterNode(chat_llm)
        self.fallback = FallbackNode(
            enabled=settings.web_search.enabled,
            max_results=settings.web_search.max_results,
            langsearch_api_key=settings.langsearch_api_key,
            langsearch_api_url=settings.web_search.api_url,
            timeout_seconds=settings.web_search.timeout_seconds,
        )
        self.generator = GeneratorNode(chat_llm)
        self.hallucination = HallucinationValidatorNode(grader_llm)
        self.quality = QualityValidatorNode(grader_llm)
        self.graph = self._build_graph()

    def run(self, query: str) -> PipelineResult:
        initial_state: AgentState = {
            "query": query,
            "retrieval_query": query,
            "retries": 0,
            "max_retries": self.settings.runtime.max_retries,
            "documents": [],
            "relevant_documents": [],
            "sub_queries": [],
            "planned_steps": [],
            "step_results": [],
            "synthesis_goal": "",
            "citations": [],
            "from_cache": False,
            "hallucination_pass": False,
            "quality_pass": False,
            "skip_self_checks": False,
            "last_failure_reason": "",
            "needs_fallback": False,
            "internal_only": False,
        }
        # Keep graph execution bounded but high enough for rewrite/validation loops.
        recursion_limit = max(60, (self.settings.runtime.max_retries + 1) * 20)
        final_state = self.graph.invoke(initial_state, {"recursion_limit": recursion_limit})
        return PipelineResult(
            query=query,
            route=final_state.get("route", "vectorstore"),
            answer=final_state.get("answer", ""),
            citations=final_state.get("citations", []),
            retries=final_state.get("retries", 0),
            from_cache=bool(final_state.get("from_cache", False)),
            cache_similarity=final_state.get("cache_similarity"),
            hallucination_pass=bool(final_state.get("hallucination_pass", False)),
            quality_pass=bool(final_state.get("quality_pass", False)),
            step_results=final_state.get("step_results", []),
        )

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("cache_lookup", self._cache_lookup)
        graph.add_node("router", self._route_query)
        graph.add_node("multi_step_plan", self._multi_step_plan)
        graph.add_node("multi_step_execute", self._multi_step_execute)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("multi_hop_retrieve", self._multi_hop_retrieve)
        graph.add_node("web_search", self._web_search)
        graph.add_node("generate", self._generate)
        graph.add_node("llm_direct", self._llm_direct)
        graph.add_node("hallucination_check", self._hallucination_check)
        graph.add_node("quality_check", self._quality_check)
        graph.add_node("cache_store", self._cache_store)

        # Cache first, then route on miss.
        graph.add_edge(START, "cache_lookup")
        graph.add_conditional_edges(
            "cache_lookup",
            self._after_cache_lookup,
            {"finish": END, "router": "router"},
        )
        graph.add_conditional_edges(
            "router",
            self._after_router,
            {
                "llm_direct": "llm_direct",
                "vectorstore": "retrieve",
                "tier2_multihop": "multi_hop_retrieve",
                "multi_step_plan": "multi_step_plan",
                "web_search": "web_search",
            },
        )
        graph.add_edge("multi_step_plan", "multi_step_execute")
        graph.add_conditional_edges(
            "multi_step_execute",
            self._after_generate,
            {"validate": "hallucination_check", "finish": "cache_store"},
        )
        graph.add_conditional_edges(
            "retrieve",
            self._after_retrieve,
            {"generate": "generate", "web_search": "web_search"},
        )
        graph.add_conditional_edges(
            "multi_hop_retrieve",
            self._after_retrieve,
            {"generate": "generate", "web_search": "web_search"},
        )
        graph.add_edge("web_search", "generate")
        graph.add_conditional_edges(
            "generate",
            self._after_generate,
            {"validate": "hallucination_check", "finish": "cache_store"},
        )
        graph.add_conditional_edges(
            "hallucination_check",
            self._after_hallucination,
            {"quality": "quality_check", "cache_store": "cache_store"},
        )
        graph.add_conditional_edges(
            "quality_check",
            self._after_quality,
            {"cache_store": "cache_store"},
        )
        graph.add_edge("llm_direct", "cache_store")
        graph.add_edge("cache_store", END)
        return graph.compile()

    def _cache_lookup(self, state: AgentState) -> AgentState:
        if not self.settings.semantic_cache.enabled:
            return {}
        hit = self.semantic_cache.lookup(state["query"])
        if hit is None:
            return {}
        return {
            "from_cache": True,
            "cache_similarity": hit.similarity,
            "route": "cache_hit",
            "answer": hit.answer,
            "citations": hit.citations,
            "quality_pass": True,
            # A cached answer may originate from any path; do not infer
            # retrieval grounding at this stage.
            "hallucination_pass": False,
        }

    def _after_cache_lookup(self, state: AgentState) -> Literal["finish", "router"]:
        if state.get("from_cache"):
            return "finish"
        return "router"

    def _route_query(self, state: AgentState) -> AgentState:
        decision = self.router.route(state["query"])
        sub_queries = [item.strip() for item in decision.sub_queries if item.strip()]
        route = decision.route
        if len(sub_queries) > 1 and route != "web_search":
            route = "tier2_multihop"
        return {
            "route": route,
            "route_reason": decision.reason,
            "route_confidence": decision.confidence,
            "sub_queries": sub_queries,
            "internal_only": _query_prefers_internal_sources(state["query"]),
        }

    def _after_router(
        self, state: AgentState
    ) -> Literal["llm_direct", "vectorstore", "tier2_multihop", "web_search", "multi_step_plan"]:
        route = state.get("route", "vectorstore")
        sub_queries = [item.strip() for item in state.get("sub_queries", []) if item.strip()]
        if _should_use_multi_step_plan(route=route, sub_queries=sub_queries):
            return "multi_step_plan"
        if route == "llm_direct":
            return "llm_direct"
        if route == "web_search":
            return "web_search"
        if route == "tier2_multihop":
            return "tier2_multihop"
        return "vectorstore"

    def _multi_step_plan(self, state: AgentState) -> AgentState:
        steps, synthesis_goal = self.planner.plan(
            query=state["query"],
            suggested_route=state.get("route", "tier2_multihop"),
            suggested_sub_queries=state.get("sub_queries", []),
        )
        steps = self._reroute_planned_steps(steps)
        return {"planned_steps": steps, "synthesis_goal": synthesis_goal}

    def _multi_step_execute(self, state: AgentState) -> AgentState:
        planned_steps = state.get("planned_steps", [])
        if not planned_steps:
            planned_steps = [
                PlannedStep(
                    sub_query=state["query"],
                    route="tier2_multihop",
                    reason="fallback missing planned steps",
                )
            ]

        step_results: list[StepResult] = []
        combined_docs: list[DocumentChunk] = []

        for step in planned_steps:
            step_answer, step_citations, step_docs = self._execute_step(step)
            step_results.append(
                StepResult(
                    sub_query=step.sub_query,
                    route=step.route,
                    reason=step.reason,
                    answer=step_answer,
                    citations=step_citations,
                )
            )
            combined_docs.extend(step_docs)

        final_answer, final_citations = self.generator.synthesize_multi_step(
            query=state["query"],
            synthesis_goal=state.get("synthesis_goal", ""),
            step_results=step_results,
            chunks=combined_docs,
        )
        return {
            "step_results": step_results,
            "documents": combined_docs,
            "relevant_documents": combined_docs,
            "answer": final_answer,
            "citations": _dedupe(final_citations),
            "skip_self_checks": len(combined_docs) == 0,
        }

    def _reroute_planned_steps(self, steps: list[PlannedStep]) -> list[PlannedStep]:
        rerouted: list[PlannedStep] = []
        for step in steps:
            forced_route = _deterministic_route_override(step.sub_query)
            if forced_route is not None:
                decision_route = forced_route
                decision_reason = "deterministic routing rule matched explicit step intent"
            else:
                decision = self.router.route(step.sub_query)
                decision_route = decision.route
                decision_reason = decision.reason
            final_route = _resolve_step_route(decision_route, step.route)
            rerouted.append(
                PlannedStep(
                    sub_query=step.sub_query,
                    route=final_route,
                    reason=(
                        f"{step.reason}; step_router={decision_route} ({decision_reason})"
                        if step.reason
                        else f"step_router={decision_route} ({decision_reason})"
                    ),
                )
            )
        return rerouted

    def _execute_step(self, step: PlannedStep) -> tuple[str, list[str], list[DocumentChunk]]:
        if step.route == "llm_direct":
            answer = self.generator.direct(step.sub_query)
            return answer, [], []

        if step.route == "web_search":
            docs = self.fallback.search(step.sub_query)
            if not docs:
                docs = self.retriever.retrieve(step.sub_query, self.settings.retrieval.top_k)
            answer, citations = self.generator.generate(step.sub_query, docs) if docs else (self.generator.direct(step.sub_query), [])
            return answer, citations, docs

        if step.route == "tier2_multihop":
            seed_queries = [step.sub_query, f"{step.sub_query} details", f"{step.sub_query} constraints"]
            docs = self.retriever.retrieve_multi_hop(seed_queries, self.settings.retrieval.top_k)
        else:
            docs = self.retriever.retrieve(step.sub_query, self.settings.retrieval.top_k)

        relevant, grades = self.doc_grader.grade(step.sub_query, docs)

        if not relevant:
            rewritten = self.rewriter.rewrite(
                query=step.sub_query,
                failure_reason="; ".join(grade.reason for grade in grades[:2]) or "low relevance",
            )
            if step.route == "tier2_multihop":
                docs = self.retriever.retrieve_multi_hop(
                    [rewritten, f"{rewritten} details", f"{rewritten} constraints"],
                    self.settings.retrieval.top_k,
                )
            else:
                docs = self.retriever.retrieve(rewritten, self.settings.retrieval.top_k)
            relevant, _ = self.doc_grader.grade(step.sub_query, docs)

        final_docs = relevant or docs
        if not final_docs:
            final_docs = self.fallback.search(step.sub_query)

        if final_docs:
            answer, citations = self.generator.generate(step.sub_query, final_docs)
            return answer, citations, final_docs

        answer = self.generator.direct(step.sub_query)
        return answer, [], []

    def _retrieve(self, state: AgentState) -> AgentState:
        return self._retrieve_with_rewrite_loop(
            user_query=state["query"],
            initial_query=state.get("retrieval_query", state["query"]),
            initial_retries=int(state.get("retries", 0)),
            max_retries=int(state.get("max_retries", 0)),
            multi_hop=False,
            initial_sub_queries=None,
            internal_only=bool(state.get("internal_only", False)),
        )

    def _multi_hop_retrieve(self, state: AgentState) -> AgentState:
        raw_sub_queries = [item.strip() for item in state.get("sub_queries", []) if item.strip()]
        return self._retrieve_with_rewrite_loop(
            user_query=state["query"],
            initial_query=state.get("retrieval_query", state["query"]),
            initial_retries=int(state.get("retries", 0)),
            max_retries=int(state.get("max_retries", 0)),
            multi_hop=True,
            initial_sub_queries=raw_sub_queries or None,
            internal_only=bool(state.get("internal_only", False)),
        )

    def _retrieve_with_rewrite_loop(
        self,
        *,
        user_query: str,
        initial_query: str,
        initial_retries: int,
        max_retries: int,
        multi_hop: bool,
        initial_sub_queries: list[str] | None,
        internal_only: bool,
    ) -> AgentState:
        current_query = initial_query
        retries = initial_retries
        sub_queries_for_hop = list(initial_sub_queries or [])

        while True:
            retrieved = self._retrieve_once(
                query=current_query,
                multi_hop=multi_hop,
                sub_queries=sub_queries_for_hop,
            )
            reranked = retrieved
            relevant, grades = self.doc_grader.grade(user_query, reranked) if reranked else ([], [])
            if relevant:
                return {
                    "documents": reranked,
                    "relevant_documents": relevant,
                    "retrieval_query": current_query,
                    "retries": retries,
                    "needs_fallback": False,
                    "last_failure_reason": "",
                }
            if retries >= max_retries:
                final_docs = reranked
                return {
                    "documents": final_docs,
                    "relevant_documents": final_docs if internal_only else [],
                    "retrieval_query": current_query,
                    "retries": retries,
                    "needs_fallback": (not internal_only),
                    "last_failure_reason": _failure_reason_from_grades(grades),
                }

            current_query = self.rewriter.rewrite(
                query=current_query,
                failure_reason=_failure_reason_from_grades(grades),
            )
            retries += 1
            if multi_hop:
                # Preserve routed sub-queries on first pass, then switch to rewritten
                # multi-hop expansions for retries.
                sub_queries_for_hop = self._default_multi_hop_queries(current_query)

    def _retrieve_once(
        self,
        *,
        query: str,
        multi_hop: bool,
        sub_queries: list[str],
    ) -> list[DocumentChunk]:
        if multi_hop:
            effective_sub_queries = sub_queries or self._default_multi_hop_queries(query)
            return self.retriever.retrieve_multi_hop(
                sub_queries=effective_sub_queries,
                top_k=self.settings.retrieval.top_k,
            )
        return self.retriever.retrieve(query=query, top_k=self.settings.retrieval.top_k)

    def _default_multi_hop_queries(self, query: str) -> list[str]:
        return [
            query,
            f"{query} key details",
            f"{query} constraints",
        ]

    def _after_retrieve(self, state: AgentState) -> Literal["generate", "web_search"]:
        if state.get("needs_fallback"):
            return "web_search"
        return "generate"

    def _web_search(self, state: AgentState) -> AgentState:
        query = state.get("retrieval_query", state["query"])
        chunks = self.fallback.search(query)
        if chunks:
            return {"documents": chunks, "relevant_documents": chunks, "route": "web_search"}
        fallback_retrieval = self.retriever.retrieve(
            query=query,
            top_k=self.settings.retrieval.top_k,
        )
        return {"documents": fallback_retrieval, "relevant_documents": fallback_retrieval, "route": "web_search"}

    def _generate(self, state: AgentState) -> AgentState:
        docs = state.get("relevant_documents") or state.get("documents", [])
        if docs:
            answer, citations = self.generator.generate(state["query"], docs)
            return {"answer": answer, "citations": citations, "skip_self_checks": False}
        if state.get("internal_only"):
            return {
                "answer": (
                    "I could not find relevant evidence in the requested internal document(s). "
                    "Please rephrase your query or verify the document name."
                ),
                "citations": [],
                "skip_self_checks": True,
            }
        answer = self.generator.direct(state["query"])
        return {"answer": answer, "citations": [], "skip_self_checks": True}

    def _after_generate(self, state: AgentState) -> Literal["validate", "finish"]:
        return "finish" if state.get("skip_self_checks") else "validate"

    def _llm_direct(self, state: AgentState) -> AgentState:
        answer = self.generator.direct(state["query"])
        return {
            "answer": answer,
            "citations": [],
            # No retrieval evidence is available in llm_direct mode, so do not
            # mark hallucination as passed by default.
            "hallucination_pass": False,
            "quality_pass": True,
        }

    def _hallucination_check(self, state: AgentState) -> AgentState:
        docs = state.get("relevant_documents") or state.get("documents", [])
        decision = self.hallucination.validate(state.get("answer", ""), docs)
        updates: AgentState = {
            "hallucination_pass": decision.passed,
            "last_failure_reason": decision.reason,
        }
        if state.get("route") == "web_search":
            # Quality stage is intentionally skipped for web search branch.
            updates["quality_pass"] = True
        return updates

    def _after_hallucination(self, state: AgentState) -> Literal["quality", "cache_store"]:
        # Web-search branch: stop after hallucination check.
        if state.get("route") == "web_search":
            return "cache_store"
        # Vectorstore and other retrieval branches continue to quality check.
        return "quality"

    def _quality_check(self, state: AgentState) -> AgentState:
        decision = self.quality.validate(state["query"], state.get("answer", ""))
        return {
            "quality_pass": decision.passed,
            "last_failure_reason": decision.reason,
        }

    def _after_quality(self, state: AgentState) -> Literal["cache_store"]:
        return "cache_store"

    def _cache_store(self, state: AgentState) -> AgentState:
        if self.settings.semantic_cache.enabled and state.get("answer") and _should_cache_answer(state):
            self.semantic_cache.store(
                query=state["query"],
                answer=state["answer"],
                citations=state.get("citations", []),
            )
        return {}


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered


def _failure_reason_from_grades(grades: list[object]) -> str:
    reasons: list[str] = []
    for grade in grades[:2]:
        reason = getattr(grade, "reason", "")
        if isinstance(reason, str) and reason.strip():
            reasons.append(reason.strip())
    return "; ".join(reasons) or "low relevance"


def _query_prefers_internal_sources(query: str) -> bool:
    lowered = " ".join(query.strip().lower().split())
    if not lowered:
        return False
    if ".pdf" in lowered:
        return True
    patterns = (
        r"\baccording to\b.{0,80}\b(pdf|document|file|guide|manual|report)\b",
        r"\bfrom\b.{0,80}\b(pdf|document|file|guide|manual|report)\b",
        r"\bin\b.{0,80}\b(pdf|document|file|guide|manual|report)\b",
    )
    return any(re.search(pattern, lowered) for pattern in patterns)


def _should_cache_answer(state: AgentState) -> bool:
    if state.get("from_cache"):
        return False
    if state.get("route") == "llm_direct":
        return bool(state.get("quality_pass", True))
    return bool(state.get("hallucination_pass")) and bool(state.get("quality_pass"))


def _should_use_multi_step_plan(
    *,
    route: str,
    sub_queries: list[str],
) -> bool:
    cleaned_sub_queries = [item.strip() for item in sub_queries if item.strip()]
    if len(cleaned_sub_queries) > 1:
        return True
    return route == "tier2_multihop"


def _resolve_step_route(
    router_route: str,
    planner_route: str,
) -> Literal["llm_direct", "vectorstore", "tier2_multihop", "web_search"]:
    if router_route in {"llm_direct", "vectorstore", "tier2_multihop", "web_search"}:
        return router_route  # type: ignore[return-value]
    if planner_route in {"llm_direct", "vectorstore", "tier2_multihop", "web_search"}:
        return planner_route  # type: ignore[return-value]
    return "vectorstore"
