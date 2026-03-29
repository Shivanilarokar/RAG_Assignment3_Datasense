from __future__ import annotations

import argparse
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable

from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".pdf"}
LOGGER = logging.getLogger(__name__)


def load_documents(data_dir: Path, pdf_parser_preference: str = "unstructured") -> list[Document]:
    """Load PDFs under ``data_dir`` with robust parsing + scanned-PDF auto handling."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    pdf_files = _discover_pdf_files(data_dir)
    if not pdf_files:
        raise ValueError(f"No PDF files found under {data_dir}")

    normalized_preference = (pdf_parser_preference or "unstructured").strip().lower()
    parser_chain = _build_pdf_parser_chain(normalized_preference)
    documents: list[Document] = []
    errors: list[str] = []
    workers = max(1, int(os.getenv("INGESTION_PDF_WORKERS", "1")))
    workers = min(workers, len(pdf_files))

    def _run_single(file_path: Path) -> tuple[Path, list[Document] | None, str | None, Exception | None]:
        try:
            active_chain = parser_chain
            if normalized_preference in {"unstructured", "unstructured_fast"} and _is_likely_scanned_pdf(file_path):
                LOGGER.info(
                    "Detected scanned PDF '%s'; switching parser chain to OCR for this file.",
                    file_path.name,
                )
                active_chain = [("pymupdf_rapidocr", _load_pdf_pymupdf_ocr)]

            loaded, parser_used = _load_with_fallbacks(
                file_path=file_path,
                parser_chain=active_chain,
            )
            return file_path, loaded, parser_used, None
        except Exception as exc:  # pragma: no cover - env/parser dependent
            return file_path, None, None, exc

    if workers == 1:
        for idx, file_path in enumerate(pdf_files, start=1):
            LOGGER.info("Parsing PDF %d/%d: %s", idx, len(pdf_files), file_path.name)
            parsed_file, loaded, parser_used, error = _run_single(file_path)
            if error is not None:
                errors.append(f"{parsed_file.name}: {error}")
                LOGGER.warning("Failed to parse PDF '%s': %s", parsed_file, error)
                continue
            assert loaded is not None and parser_used is not None
            _attach_metadata(loaded, parsed_file, parser_used)
            documents.extend(loaded)
            LOGGER.info("Parsed '%s' with '%s' into %d chunks", parsed_file.name, parser_used, len(loaded))
    else:
        LOGGER.info("Parsing %d PDFs with %d worker(s)", len(pdf_files), workers)
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pdf-loader") as pool:
            futures = {pool.submit(_run_single, file_path): file_path for file_path in pdf_files}
            for future in as_completed(futures):
                parsed_file, loaded, parser_used, error = future.result()
                if error is not None:
                    errors.append(f"{parsed_file.name}: {error}")
                    LOGGER.warning("Failed to parse PDF '%s': %s", parsed_file, error)
                    continue
                assert loaded is not None and parser_used is not None
                _attach_metadata(loaded, parsed_file, parser_used)
                documents.extend(loaded)
                LOGGER.info("Parsed '%s' with '%s' into %d chunks", parsed_file.name, parser_used, len(loaded))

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

    raise RuntimeError(last_exception or "No parser produced text")


def _build_pdf_parser_chain(preference: str) -> list[tuple[str, Callable[[Path], list[Document]]]]:
    normalized = (preference or "unstructured").strip().lower()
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
        "rapidocr": "pymupdf_rapidocr",
    }
    preferred_name = alias_map.get(normalized, "unstructured_fast")
    if normalized and normalized not in alias_map:
        LOGGER.info(
            "Unknown pdf_parser_preference='%s'; defaulting to '%s'.",
            preference,
            preferred_name,
        )

    chains: dict[str, list[tuple[str, Callable[[Path], list[Document]]]]] = {
        "unstructured_fast": [
            ("unstructured_fast", _load_pdf_unstructured_fast),
            ("pymupdf_extract_images", _load_pdf_pymupdf),
            ("pypdf_fallback", _load_pdf_pypdf),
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
        ],
        "pypdf_fallback": [
            ("pypdf_fallback", _load_pdf_pypdf),
            ("pymupdf_extract_images", _load_pdf_pymupdf),
        ],
        "pymupdf_rapidocr": [
            ("pymupdf_rapidocr", _load_pdf_pymupdf_ocr),
        ],
    }
    return chains[preferred_name]


def _is_likely_scanned_pdf(file_path: Path) -> bool:
    try:
        import fitz  # pymupdf
    except Exception:
        return False

    sample_pages = 6
    min_text_chars = 50
    try:
        doc = fitz.open(str(file_path))
        try:
            limit = min(sample_pages, doc.page_count)
            text_chars = 0
            for i in range(limit):
                text_chars += len((doc[i].get_text("text") or "").strip())
            return text_chars < min_text_chars
        finally:
            doc.close()
    except Exception:
        return False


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
    # 0 or negative means process all pages.
    ocr_max_pages = int(os.getenv("INGESTION_OCR_MAX_PAGES", "0"))
    ocr_dpi = max(100, int(os.getenv("INGESTION_OCR_DPI", "120")))
    docs: list[Document] = []
    try:
        pages_to_read = pdf.page_count if ocr_max_pages <= 0 else min(pdf.page_count, ocr_max_pages)
        if ocr_max_pages > 0 and pdf.page_count > pages_to_read:
            LOGGER.info(
                "OCR page cap applied for '%s': processing %d/%d pages (set INGESTION_OCR_MAX_PAGES to change).",
                file_path.name,
                pages_to_read,
                pdf.page_count,
            )
        for page_idx in range(pages_to_read):
            page = pdf[page_idx]
            pix = page.get_pixmap(dpi=ocr_dpi)
            png_bytes = pix.tobytes("png")
            result, _ = ocr(png_bytes)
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
                        "ocr_dpi": ocr_dpi,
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
