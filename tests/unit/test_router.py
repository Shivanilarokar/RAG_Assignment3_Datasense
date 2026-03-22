from __future__ import annotations

from src.nodes.router import _deterministic_route_override


def test_router_forces_vectorstore_for_pdf_reference() -> None:
    route = _deterministic_route_override(
        "According to Project_Management_Guide.pdf, what is a project charter?"
    )
    assert route == "vectorstore"


def test_router_forces_web_search_for_explicit_live_news_intent() -> None:
    route = _deterministic_route_override("Search the web for latest AI headlines this week")
    assert route == "web_search"


def test_router_forces_multihop_for_two_pdf_compare_query() -> None:
    route = _deterministic_route_override(
        "From Tribal_communitiesLaws_In_India.pdf and Project_Management_Guide.pdf, compare governance principles."
    )
    assert route == "tier2_multihop"


def test_router_forces_multihop_for_then_sequence_query() -> None:
    route = _deterministic_route_override(
        "According to Project_Management_Guide.pdf, explain project charter, and then explain risk register, and then compare both."
    )
    assert route == "tier2_multihop"


def test_router_forces_multihop_for_synthesis_recommendation_query() -> None:
    route = _deterministic_route_override(
        "Explain adaptive RAG, corrective RAG, and self-RAG, then recommend execution order for production."
    )
    assert route == "tier2_multihop"


def test_router_allows_llm_direct_for_simple_math() -> None:
    route = _deterministic_route_override("what is 2+3?")
    assert route == "llm_direct"


def test_router_returns_none_when_no_override_matches() -> None:
    route = _deterministic_route_override("Explain retrieval augmented generation.")
    assert route is None
