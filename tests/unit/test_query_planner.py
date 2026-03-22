from __future__ import annotations

from types import SimpleNamespace


from src.nodes.query_planner import QueryPlannerNode


class _FakeStructuredPlanner:
    def __init__(self, response: SimpleNamespace):
        self._response = response

    def invoke(self, _prompt: str) -> SimpleNamespace:
        return self._response


class _FakeLLM:
    def __init__(self, response: SimpleNamespace):
        self._response = response

    def with_structured_output(self, _schema: object) -> _FakeStructuredPlanner:
        return _FakeStructuredPlanner(self._response)


def _empty_plan_response() -> SimpleNamespace:
    return SimpleNamespace(decomposition_needed=False, synthesis_goal="", steps=[])


def test_planner_heuristic_decomposes_compound_pdf_query() -> None:
    planner = QueryPlannerNode(_FakeLLM(_empty_plan_response()))

    steps, synthesis_goal = planner.plan(
        query=(
            "According to Project_Management_Guide.pdf, explain project charter, "
            "and then explain risk register, and then compare both."
        ),
        suggested_route="tier2_multihop",
        suggested_sub_queries=[],
    )

    assert len(steps) >= 3
    assert any("project charter" in step.sub_query.lower() for step in steps)
    assert any("risk register" in step.sub_query.lower() for step in steps)
    assert any("compare" in step.sub_query.lower() for step in steps)
    assert all(".pdf" in step.sub_query.lower() for step in steps)
    assert "combine" in synthesis_goal.lower() or "resolve" in synthesis_goal.lower()


def test_planner_heuristic_routes_latest_step_to_web_search() -> None:
    planner = QueryPlannerNode(_FakeLLM(_empty_plan_response()))

    steps, _ = planner.plan(
        query="Explain adaptive RAG, and then find latest AI headlines today.",
        suggested_route="tier2_multihop",
        suggested_sub_queries=["Explain adaptive RAG", "Find latest AI headlines today"],
    )

    assert len(steps) == 2
    routes = [step.route for step in steps]
    assert "web_search" in routes
    assert "vectorstore" in routes


def test_planner_preserves_valid_llm_multi_step_output() -> None:
    llm_response = SimpleNamespace(
        decomposition_needed=True,
        synthesis_goal="Compare both answers and provide a recommendation.",
        steps=[
            SimpleNamespace(
                sub_query="Explain adaptive RAG.",
                route="vectorstore",
                reason="internal concept",
            ),
            SimpleNamespace(
                sub_query="Explain self-RAG.",
                route="vectorstore",
                reason="internal concept",
            ),
        ],
    )
    planner = QueryPlannerNode(_FakeLLM(llm_response))

    steps, synthesis_goal = planner.plan(
        query="Explain adaptive RAG and self-RAG, then compare both.",
        suggested_route="tier2_multihop",
        suggested_sub_queries=[],
    )

    assert len(steps) == 2
    assert steps[0].reason == "internal concept"
    assert steps[1].reason == "internal concept"
    assert synthesis_goal == "Compare both answers and provide a recommendation."
