from __future__ import annotations

import argparse
import io
import logging
import os
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from langchain_core.documents import Document
from PIL import Image

SUPPORTED_EXTENSIONS = {".pdf"}
LOGGER = logging.getLogger(__name__)


def load_documents(data_dir: Path, pdf_parser_preference: str = "unstructured") -> list[Document]:
    """Load every PDF under ``data_dir`` using the preferred parser with fallbacks."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    pdf_files = _discover_pdf_files(data_dir)
    if not pdf_files:
        raise ValueError(f"No PDF files found under {data_dir}")

    parser_chain = _build_pdf_parser_chain(pdf_parser_preference)
    documents: list[Document] = []
    errors: list[str] = []

    for idx, file_path in enumerate(pdf_files, start=1):
        LOGGER.info("Parsing PDF %d/%d: %s", idx, len(pdf_files), file_path.name)
        active_chain = parser_chain
        if _is_likely_scanned_pdf(file_path):
            LOGGER.info(
                "Detected scanned PDF '%s'; switching directly to OCR parser for faster reliable extraction.",
                file_path.name,
            )
            active_chain = [("pymupdf_rapidocr", _load_pdf_pymupdf_ocr)]
        try:
            loaded, parser_used = _load_with_fallbacks(
                file_path=file_path,
                parser_chain=active_chain,
            )
        except Exception as exc:
            errors.append(f"{file_path.name}: {exc}")
            LOGGER.warning("Failed to parse PDF '%s': %s", file_path, exc)
            continue

        _attach_metadata(loaded, file_path, parser_used)
        documents.extend(loaded)
        LOGGER.info("Parsed '%s' with '%s' into %d chunks", file_path.name, parser_used, len(loaded))

    if documents:
        LOGGER.info("Loaded %d documents from %d PDF files under '%s'", len(documents), len(pdf_files), data_dir)
        return documents

    detail = "; ".join(errors[:3]) if errors else "unknown parser failure"
    raise RuntimeError(f"Failed to parse all PDFs under {data_dir}. Details: {detail}")


def _load_with_fallbacks(
    *,
    file_path: Path,
    parser_chain: list[tuple[str, Callable[[Path], list[Document]]]],
) -> tuple[list[Document], str]:
    last_exception: Exception | None = None
    for parser_name, parser_fn in parser_chain:
        if parser_name.startswith("unstructured") and _should_skip_unstructured(file_path):
            LOGGER.info(
                "Skipping parser '%s' for large PDF '%s'; using faster fallback parsers.",
                parser_name,
                file_path.name,
            )
            continue
        try:
            docs = parser_fn(file_path)
            docs = [doc for doc in docs if doc.page_content and doc.page_content.strip()]
            if not docs:
                continue
            return docs, parser_name
        except Exception as exc:  # pragma: no cover - parser/env specific
            last_exception = exc
            LOGGER.debug("Parser '%s' failed for '%s': %s", parser_name, file_path.name, exc)
            continue
    # Final safety net: try OCR if all faster parsers failed.
    try:
        ocr_docs = _load_pdf_pymupdf_ocr(file_path)
        ocr_docs = [doc for doc in ocr_docs if doc.page_content and doc.page_content.strip()]
        if ocr_docs:
            return ocr_docs, "pymupdf_rapidocr"
    except Exception as exc:  # pragma: no cover - dependency specific
        last_exception = exc

    raise RuntimeError(last_exception or "No parser produced text")


def _build_pdf_parser_chain(preference: str) -> list[tuple[str, Callable[[Path], list[Document]]]]:
    normalized = (preference or "").strip().lower()
    alias_map = {
        "unstructured": "unstructured_fast",
        "unstructured_fast": "unstructured_fast",
        "unstructured_hi_res": "unstructured_hi_res",
        "pymupdf": "pymupdf_extract_images",
        "pymupdf_extract_images": "pymupdf_extract_images",
        "pypdf": "pypdf_fallback",
        "pypdf_fallback": "pypdf_fallback",
        "ocr": "pymupdf_rapidocr",
        "pymupdf_rapidocr": "pymupdf_rapidocr",
    }
    preferred_name = alias_map.get(normalized, "unstructured_fast")
    if normalized and normalized not in alias_map:
        LOGGER.info(
            "Unknown pdf_parser_preference='%s'; defaulting to '%s'.",
            preference,
            preferred_name,
        )

    # Keep default ingestion fast: no OCR/hi_res unless explicitly requested.
    chains: dict[str, list[tuple[str, Callable[[Path], list[Document]]]]] = {
        "unstructured_fast": [
            ("pymupdf_extract_images", _load_pdf_pymupdf),
            ("pypdf_fallback", _load_pdf_pypdf),
            ("unstructured_fast", _load_pdf_unstructured_fast),
        ],
        "unstructured_hi_res": [
            ("unstructured_hi_res", _load_pdf_unstructured_hi_res),
            ("unstructured_fast", _load_pdf_unstructured_fast),
            ("pymupdf_extract_images", _load_pdf_pymupdf),
            ("pypdf_fallback", _load_pdf_pypdf),
        ],
        "pymupdf_extract_images": [
            ("pymupdf_extract_images", _load_pdf_pymupdf),
            ("pypdf_fallback", _load_pdf_pypdf),
            ("unstructured_fast", _load_pdf_unstructured_fast),
        ],
        "pypdf_fallback": [
            ("pypdf_fallback", _load_pdf_pypdf),
            ("pymupdf_extract_images", _load_pdf_pymupdf),
            ("unstructured_fast", _load_pdf_unstructured_fast),
        ],
        "pymupdf_rapidocr": [
            ("pymupdf_rapidocr", _load_pdf_pymupdf_ocr),
            ("pymupdf_extract_images", _load_pdf_pymupdf),
            ("pypdf_fallback", _load_pdf_pypdf),
        ],
    }
    return chains[preferred_name]


def _attach_metadata(docs: Iterable[Document], file_path: Path, parser_name: str) -> None:
    source_file = file_path.name
    source_file_key = _canonical_doc_name(source_file)
    for doc in docs:
        doc.metadata["source"] = str(file_path)
        doc.metadata["source_file"] = source_file
        doc.metadata["source_file_key"] = source_file_key
        doc.metadata["source_type"] = "pdf"
        doc.metadata["pdf_parser"] = parser_name


def _discover_pdf_files(data_dir: Path) -> list[Path]:
    return sorted(
        path for path in data_dir.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _canonical_doc_name(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _should_skip_unstructured(file_path: Path) -> bool:
    """
    Prevent very slow ingestion on very large PDFs when `unstructured` is configured.
    This keeps default behavior for small/medium files while avoiding long stalls.
    """
    max_size_mb = 12.0
    max_pages = 120

    try:
        size_mb = file_path.stat().st_size / (1024 * 1024)
        if size_mb > max_size_mb:
            return True
    except Exception:
        return False

    try:
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        return len(reader.pages) > max_pages
    except Exception:
        # If page inspection fails, do not block unstructured by default.
        return False


def _is_likely_scanned_pdf(file_path: Path) -> bool:
    """
    Fast heuristic: if sampled pages contain nearly no extractable text,
    treat PDF as scanned/image-based and use OCR directly.
    """
    try:
        import fitz  # pymupdf
    except Exception:
        return False

    sample_pages = 8
    min_text_chars = 50

    try:
        doc = fitz.open(str(file_path))
        try:
            limit = min(doc.page_count, sample_pages)
            text_chars = 0
            for page_idx in range(limit):
                text_chars += len((doc[page_idx].get_text("text") or "").strip())
            return text_chars < min_text_chars
        finally:
            doc.close()
    except Exception:
        return False


def _load_pdf_unstructured_hi_res(file_path: Path) -> list[Document]:
    try:
        from langchain_community.document_loaders import UnstructuredPDFLoader
    except Exception as exc:  # pragma: no cover - dependency specific
        raise RuntimeError(
            "Unstructured parser is required for PDF loading. Install with:\n"
            "  uv pip install \"unstructured[pdf]\""
        ) from exc

    return UnstructuredPDFLoader(str(file_path), mode="elements", strategy="hi_res").load()


def _load_pdf_unstructured_fast(file_path: Path) -> list[Document]:
    try:
        from langchain_community.document_loaders import UnstructuredPDFLoader
    except Exception as exc:  # pragma: no cover - dependency specific
        raise RuntimeError(
            "Unstructured parser is required for PDF loading. Install with:\n"
            "  uv pip install \"unstructured[pdf]\""
        ) from exc
    return UnstructuredPDFLoader(str(file_path), mode="elements", strategy="fast").load()


def _load_pdf_pymupdf(file_path: Path) -> list[Document]:
    try:
        from langchain_community.document_loaders import PyMuPDFLoader
    except Exception as exc:  # pragma: no cover - dependency specific
        raise RuntimeError("PyMuPDF loader unavailable. Install with: uv pip install pymupdf") from exc
    return PyMuPDFLoader(str(file_path), mode="single", extract_images=False).load()


def _load_pdf_pypdf(file_path: Path) -> list[Document]:
    try:
        from langchain_community.document_loaders import PyPDFLoader
    except Exception as exc:  # pragma: no cover - dependency specific
        raise RuntimeError("PyPDF loader unavailable. Install with: uv pip install pypdf") from exc
    return PyPDFLoader(str(file_path), mode="single", extract_images=False).load()


def _load_pdf_pymupdf_ocr(file_path: Path) -> list[Document]:
    try:
        import fitz  # pymupdf
        from rapidocr_onnxruntime import RapidOCR
    except Exception as exc:  # pragma: no cover - dependency specific
        raise RuntimeError(
            "OCR fallback requires pymupdf + rapidocr-onnxruntime.\n"
            "Install with: uv pip install pymupdf rapidocr-onnxruntime"
        ) from exc

    ocr = RapidOCR()
    pdf = fitz.open(str(file_path))
    ocr_max_pages = max(1, int(os.getenv("INGESTION_OCR_MAX_PAGES", "40")))
    docs: list[Document] = []
    try:
        pages_to_read = min(pdf.page_count, ocr_max_pages)
        for page_idx in range(pages_to_read):
            page = pdf[page_idx]
            pix = page.get_pixmap(dpi=200)
            png_bytes = pix.tobytes("png")
            image = Image.open(io.BytesIO(png_bytes)).convert("RGB")
            image_np = np.array(image)
            result, _ = ocr(image_np)
            if not result:
                continue
            ordered = sorted(result, key=lambda item: (item[0][0][1], item[0][0][0]))
            lines = [
                str(item[1]).strip()
                for item in ordered
                if len(item) > 1 and str(item[1]).strip()
            ]
            text = "\n".join(lines).strip()
            if not text:
                continue
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "page": page_idx,
                        "ocr_engine": "rapidocr_onnxruntime",
                        "ocr_page_limit": pages_to_read,
                    },
                )
            )
    finally:
        pdf.close()
    return docs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load PDFs into LangChain Documents.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing PDFs")
    parser.add_argument(
        "--pdf-parser-preference",
        type=str,
        default="unstructured",
        help="Preferred parser: pymupdf | pypdf | ocr | unstructured",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    try:
        docs = load_documents(args.data_dir, pdf_parser_preference=args.pdf_parser_preference)
        print(f"Loaded documents: {len(docs)}")
        if docs:
            print(f"First source: {docs[0].metadata.get('source', 'unknown')}")
            print(f"Parser used: {docs[0].metadata.get('pdf_parser', 'unknown')}")
    except Exception as exc:  # pragma: no cover
        LOGGER.error("%s", exc)
        raise SystemExit(1)
