from __future__ import annotations

from langchain_core.documents import Document


from src.nodes.retriever import RetrieverNode


class _FakeIndexer:
    def similarity_search(self, query: str, top_k: int, metadata_filter: dict | None = None):
        docs = [
            (
                Document(
                    page_content="Project charter is a formal authorization document.",
                    metadata={
                        "source": r"data\Project_Management_Guide.pdf",
                        "source_file_key": "projectmanagementguidepdf",
                        "chunk_id": "a1",
                        "parent_id": "p-a",
                        "parent_text": "Parent section about project initiation and charter responsibilities.",
                    },
                ),
                0.91,
            ),
            (
                Document(
                    page_content="PESA provides gram sabha powers in scheduled areas.",
                    metadata={
                        "source": r"data\Tribal_communitiesLaws_In_India.pdf",
                        "source_file_key": "tribalcommunitieslawsinindiapdf",
                        "chunk_id": "b1",
                        "parent_id": "p-b",
                        "parent_text": "Parent section about tribal governance and constitutional protections.",
                    },
                ),
                0.89,
            ),
        ]
        if metadata_filter:
            key = metadata_filter.get("source_file_key", {}).get("$eq")
            docs = [item for item in docs if item[0].metadata.get("source_file_key") == key]
        return docs[:top_k]


def test_retriever_filters_to_explicit_pdf_source() -> None:
    retriever = RetrieverNode(_FakeIndexer())  # type: ignore[arg-type]
    chunks = retriever.retrieve(
        "According to Project_Management_Guide.pdf, what is a project charter?",
        top_k=5,
    )
    assert chunks
    assert all("project_management_guide.pdf" in item.source.lower().replace("\\", "/") for item in chunks)


def test_retriever_returns_empty_when_explicit_pdf_not_present() -> None:
    retriever = RetrieverNode(_FakeIndexer())  # type: ignore[arg-type]
    chunks = retriever.retrieve(
        "According to Some_Other_File.pdf, what is project charter?",
        top_k=5,
    )
    assert chunks == []


def test_retriever_returns_results_from_both_explicit_sources() -> None:
    retriever = RetrieverNode(_FakeIndexer())  # type: ignore[arg-type]
    chunks = retriever.retrieve(
        "From Tribal_communitiesLaws_In_India.pdf and Project_Management_Guide.pdf, compare governance principles.",
        top_k=6,
    )
    sources = {item.source.lower().replace("\\", "/") for item in chunks}
    assert any("project_management_guide.pdf" in source for source in sources)
    assert any("tribal_communitieslaws_in_india.pdf" in source for source in sources)


def test_retriever_enriches_child_with_parent_context() -> None:
    retriever = RetrieverNode(_FakeIndexer())  # type: ignore[arg-type]
    chunks = retriever.retrieve(
        "According to Project_Management_Guide.pdf, what is a project charter?",
        top_k=2,
    )
    assert chunks
    assert any(chunk.metadata.get("chunk_level") == "parent_context" for chunk in chunks)
    assert any(chunk.chunk_id.startswith("parent-") for chunk in chunks)
