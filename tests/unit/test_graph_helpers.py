from __future__ import annotations


from src.graph import (
    _query_prefers_internal_sources,
    _resolve_step_route,
    _should_cache_answer,
    _should_use_multi_step_plan,
)


def test_should_cache_answer_llm_direct_uses_quality_only() -> None:
    assert _should_cache_answer(
        {
            "from_cache": False,
            "route": "llm_direct",
            "quality_pass": True,
            "hallucination_pass": False,
        }
    )


def test_should_cache_answer_retrieval_requires_both_checks() -> None:
    assert _should_cache_answer(
        {
            "from_cache": False,
            "route": "vectorstore",
            "quality_pass": True,
            "hallucination_pass": True,
        }
    )
    assert not _should_cache_answer(
        {
            "from_cache": False,
            "route": "vectorstore",
            "quality_pass": True,
            "hallucination_pass": False,
        }
    )


def test_query_prefers_internal_sources_for_pdf_query() -> None:
    assert _query_prefers_internal_sources(
        "According to Project_Management_Guide.pdf, what is a project charter?"
    )


def test_query_prefers_internal_sources_false_for_live_news_query() -> None:
    assert not _query_prefers_internal_sources("What are the latest AI headlines today?")


def test_should_use_multi_step_plan_for_tier2_without_explicit_sub_queries() -> None:
    assert _should_use_multi_step_plan(route="tier2_multihop", sub_queries=[])


def test_should_use_multi_step_plan_for_multiple_sub_queries() -> None:
    assert _should_use_multi_step_plan(route="vectorstore", sub_queries=["one", "two"])


def test_should_use_multi_step_plan_false_for_single_non_tier2_query() -> None:
    assert not _should_use_multi_step_plan(route="vectorstore", sub_queries=["one"])


def test_resolve_step_route_prefers_router_route() -> None:
    assert _resolve_step_route(router_route="web_search", planner_route="vectorstore") == "web_search"


def test_resolve_step_route_falls_back_to_planner_route() -> None:
    assert _resolve_step_route(router_route="invalid", planner_route="llm_direct") == "llm_direct"
