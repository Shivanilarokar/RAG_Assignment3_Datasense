from __future__ import annotations

from langchain_core.language_models import BaseChatModel


class QueryRewriterNode:
    def __init__(self, llm: BaseChatModel):
        self._llm = llm

    def rewrite(self, query: str, failure_reason: str) -> str:
        rewritten = self._llm.invoke(
            "Rewrite the query to improve retrieval precision.\n"
            f"Original query: {query}\n"
            f"Failure reason: {failure_reason}\n"
            "Return only the rewritten query."
        )
        return rewritten.content.strip() if hasattr(rewritten, "content") else str(rewritten).strip()

