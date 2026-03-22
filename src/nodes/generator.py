from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from src.models import DocumentChunk, StepResult


class GeneratorNode:
    def __init__(self, llm: BaseChatModel):
        self._llm = llm

    def generate(self, query: str, chunks: list[DocumentChunk]) -> tuple[str, list[str]]:
        context, citations = _build_context(chunks)
        response = self._llm.invoke(
            "You are a grounded RAG answerer.\n"
            "Use only provided context and cite sources as [1], [2], etc.\n"
            f"Question: {query}\n\n"
            f"Context:\n{context}\n\n"
            "If context is insufficient, explicitly say what is missing."
        )
        answer = response.content.strip() if hasattr(response, "content") else str(response).strip()
        return answer, citations

    def direct(self, query: str) -> str:
        response = self._llm.invoke(
            "Answer directly and concisely. If unsure, clearly state uncertainty.\n"
            f"Question: {query}"
        )
        return response.content.strip() if hasattr(response, "content") else str(response).strip()

    def synthesize_multi_step(
        self,
        query: str,
        synthesis_goal: str,
        step_results: list[StepResult],
        chunks: list[DocumentChunk],
    ) -> tuple[str, list[str]]:
        context, citations = _build_context(chunks)
        step_summary = "\n".join(
            f"- Step {idx + 1} [{item.route}] Q: {item.sub_query}\n  A: {item.answer}"
            for idx, item in enumerate(step_results)
        )
        response = self._llm.invoke(
            "You are a synthesis engine for multi-step agentic RAG.\n"
            "Combine step-level answers into one coherent final response.\n"
            "Preserve facts from evidence context and include citation markers by explicitly identifying sources\n"
            f"User query: {query}\n"
            f"Synthesis goal: {synthesis_goal}\n\n"
            f"Step results:\n{step_summary}\n\n"
            f"Evidence context:\n{context}"
        )
        answer = response.content.strip() if hasattr(response, "content") else str(response).strip()
        return answer, citations


def _build_context(chunks: list[DocumentChunk]) -> tuple[str, list[str]]:
    if not chunks:
        return "No documents available.", []
    rows: list[str] = []
    source_to_index: dict[str, int] = {}
    ordered_sources: list[str] = []
    for chunk in chunks:
        source = chunk.source
        if source not in source_to_index:
            source_to_index[source] = len(source_to_index) + 1
            ordered_sources.append(source)
        idx = source_to_index[source]
        text = chunk.text.replace("\n", " ").strip()
        if len(text) > 1000:
            text = text[:997] + "..."
        rows.append(f"[{idx}] source={chunk.source}\n{text}")
    citations = [f"[{source_to_index[source]}] {source}" for source in ordered_sources]
    return "\n\n".join(rows), citations
