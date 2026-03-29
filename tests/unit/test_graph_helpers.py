from __future__ import annotations

from src.graph import AgenticRAGGraph, _should_cache_answer


def test_after_generate_skips_self_checks_to_cache_store() -> None:
    assert AgenticRAGGraph._after_generate(None, {"skip_self_checks": True}) == "cache_store"
    assert AgenticRAGGraph._after_generate(None, {"skip_self_checks": False}) == "validate"


def test_after_hallucination_runs_quality_for_web_search() -> None:
    assert AgenticRAGGraph._after_hallucination(None, {"route": "web_search"}) == "quality"
    assert AgenticRAGGraph._after_hallucination(None, {"route": "vectorstore"}) == "quality"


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
            "route": "multihop",
            "quality_pass": True,
            "hallucination_pass": True,
        }
    )
    assert not _should_cache_answer(
        {
            "from_cache": False,
            "route": "multihop",
            "quality_pass": True,
            "hallucination_pass": False,
        }
    )
