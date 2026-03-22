from __future__ import annotations

from src.models import DocumentChunk
from src.nodes.generator import _build_context


def test_build_context_dedupes_citations_by_source() -> None:
    chunks = [
        DocumentChunk(
            chunk_id="1",
            text="one",
            source=r"data\Project_Management_Guide.pdf",
            score=0.9,
            metadata={},
        ),
        DocumentChunk(
            chunk_id="2",
            text="two",
            source=r"data\Project_Management_Guide.pdf",
            score=0.8,
            metadata={},
        ),
        DocumentChunk(
            chunk_id="3",
            text="three",
            source=r"data\Tribal_communitiesLaws_In_India.pdf",
            score=0.7,
            metadata={},
        ),
    ]

    _, citations = _build_context(chunks)

    assert len(citations) == 2
    assert citations[0].startswith("[1]")
    assert citations[1].startswith("[2]")
