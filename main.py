from __future__ import annotations

import argparse
import time
import warnings

warnings.filterwarnings(
    "ignore",
    message=r".*doesn't match a supported version.*",
)

from src.config import Settings
from src.graph import AgenticRAGGraph
from src.ingestion.chunker import chunk_documents_by_strategy
from src.ingestion.document_loader import load_documents
from src.ingestion.indexer import PineconeIndexer
from src.utils.logger import get_logger, setup_logging


def _print_pipeline_result(result, header: str | None = None) -> None:
    print("\n" + "=" * 90)
    if header:
        print(header)
    print(f"Query: {result.query}")
    print(f"Route: {result.route}")
    print(f"From Cache: {result.from_cache}")
    if result.cache_similarity is not None:
        print(f"Cache Similarity: {result.cache_similarity:.4f}")
    print(f"Retries: {result.retries}")
    if result.route not in {"llm_direct", "cache_hit"}:
        print(f"Hallucination Pass: {result.hallucination_pass}")
    print(f"Quality Pass: {result.quality_pass}")
    if getattr(result, "step_results", None):
        print("Step Breakdown:")
        for idx, step in enumerate(result.step_results, start=1):
            print(f"  {idx}. route={step.route} | sub_query={step.sub_query}")
            print(f"     reason={step.reason}")
    print("-" * 90)
    print(result.answer)
    print("-" * 90)
    if result.citations:
        print("Citations:")
        for citation in result.citations:
            print(f"- {citation}")
    else:
        print("Citations: none")
    print("=" * 90)


def run_ingestion(settings: Settings) -> None:
    logger = get_logger(__name__)
    ingestion_start = time.perf_counter()

    load_start = time.perf_counter()
    documents = load_documents(
        settings.ingestion.data_dir,
        pdf_parser_preference=settings.ingestion.pdf_parser_preference,
    )
    logger.info(
        "Loaded %d parsed docs in %.2fs",
        len(documents),
        time.perf_counter() - load_start,
    )

    chunk_start = time.perf_counter()
    chunk_output = chunk_documents_by_strategy(
        documents=documents,
        strategy=settings.ingestion.chunk_strategy,
        parent_chunk_size=settings.ingestion.parent_chunk_size,
        child_chunk_size=settings.ingestion.child_chunk_size,
        chunk_overlap=settings.ingestion.chunk_overlap,
    )
    chunks_to_index = chunk_output.chunk_documents
    logger.info(
        "Chunk strategy=%s | parent=%d | chunks=%d",
        chunk_output.strategy,
        len(chunk_output.parent_documents),
        len(chunks_to_index),
    )
    logger.info("Chunking completed in %.2fs", time.perf_counter() - chunk_start)

    upsert_start = time.perf_counter()
    indexer = PineconeIndexer(settings)
    logger.info("Clearing Pinecone namespace '%s' before fresh ingestion.", indexer.namespace)
    indexer.clear_namespace()
    indexed_count = indexer.upsert_documents(chunks_to_index)
    logger.info("Indexed %d chunks into Pinecone index '%s'.", indexed_count, settings.pinecone.index_name)
    logger.info("Pinecone upsert completed in %.2fs", time.perf_counter() - upsert_start)
    logger.info("Total ingestion time: %.2fs", time.perf_counter() - ingestion_start)


def run_query(settings: Settings, query: str) -> None:
    graph = AgenticRAGGraph(settings)
    result = graph.run(query=query)
    _print_pipeline_result(result)


def run_demo(settings: Settings) -> None:
    logger = get_logger(__name__)
    demo_queries = [
        "According to Project_Management_Guide.pdf, what is a project charter?",
        "Summarize Gram Sabha powers from Tribal_communitiesLaws_In_India.pdf.",
        "Give a brief biography of Priyanka Chopra Jonas.",
    ]
    graph = AgenticRAGGraph(settings)
    for query in demo_queries:
        logger.info("Running demo query: %s", query)
        result = graph.run(query=query)
        _print_pipeline_result(result, header=f"Demo Query: {query}")



def main() -> None:
    parser = argparse.ArgumentParser(description="Production Agentic RAG (LangGraph + LangChain + Pinecone)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("ingest", help="Load documents with LangChain loaders and index to Pinecone")
    ask_parser = subparsers.add_parser("ask", help="Ask a query through the full agentic graph")
    ask_parser.add_argument("query", type=str)
    subparsers.add_parser("demo", help="Run demo queries")

    args = parser.parse_args()
    settings = Settings.from_yaml("config.yaml")
    setup_logging(settings.app.log_level)

    if args.command == "ingest":
        run_ingestion(settings)
        return
    if args.command == "ask":
        run_query(settings, args.query)
        return
    run_demo(settings)


if __name__ == "__main__":
    main()
