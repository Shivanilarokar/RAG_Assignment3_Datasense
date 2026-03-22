from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4

import pytest
from langchain_core.documents import Document

import src.ingestion.document_loader as document_loader
from src.ingestion.document_loader import load_documents


def _make_local_tmp_dir() -> Path:
    temp_root = Path("tests") / "_tmp_runtime"
    temp_root.mkdir(parents=True, exist_ok=True)
    case_dir = temp_root / uuid4().hex
    case_dir.mkdir(parents=True, exist_ok=True)
    return case_dir


def test_load_documents_requires_pdf() -> None:
    tmp_path = _make_local_tmp_dir()
    try:
        note = tmp_path / "sample.txt"
        note.write_text("not a pdf", encoding="utf-8")
        with pytest.raises(ValueError, match="No PDF files found"):
            load_documents(tmp_path)
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


def test_loader_prefers_requested_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    tmp_path = _make_local_tmp_dir()
    try:
        pdf = tmp_path / "sample.pdf"
        pdf.write_bytes(b"%PDF-1.4")

        monkeypatch.setattr(
            document_loader,
            "_load_pdf_pymupdf",
            lambda _path: [Document(page_content="pymupdf", metadata={})],
        )
        monkeypatch.setattr(
            document_loader,
            "_load_pdf_pypdf",
            lambda _path: [Document(page_content="pypdf", metadata={})],
        )

        docs = load_documents(tmp_path, pdf_parser_preference="pymupdf")
        assert len(docs) == 1
        assert docs[0].page_content == "pymupdf"
        assert docs[0].metadata["pdf_parser"] == "pymupdf_extract_images"
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


def test_loader_falls_back_when_primary_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    tmp_path = _make_local_tmp_dir()
    try:
        pdf = tmp_path / "sample.pdf"
        pdf.write_bytes(b"%PDF-1.4")

        def _fail(_path: Path):
            raise RuntimeError("primary failed")

        monkeypatch.setattr(document_loader, "_load_pdf_pymupdf", _fail)
        monkeypatch.setattr(
            document_loader,
            "_load_pdf_pypdf",
            lambda _path: [Document(page_content="fallback", metadata={})],
        )

        docs = load_documents(tmp_path, pdf_parser_preference="pymupdf")
        assert len(docs) == 1
        assert docs[0].page_content == "fallback"
        assert docs[0].metadata["pdf_parser"] == "pypdf_fallback"
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)
