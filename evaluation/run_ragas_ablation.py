from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings
from src.graph import AgenticRAGGraph
from src.ingestion.chunker import chunk_documents_by_strategy
from src.ingestion.document_loader import load_documents
from src.ingestion.indexer import PineconeIndexer


@dataclass(frozen=True)
class TierQuestion:
    tier: str
    expected_route: str
    question: str


@dataclass(frozen=True)
class StrategyRunStats:
    strategy: str
    namespace: str
    ingestion_seconds: float
    loaded_docs: int
    indexed_chunks: int
    route_accuracy: float
    avg_retries: float
    cache_hit_pct: float
    faithfulness: float | None
    answer_relevancy: float | None
    context_precision: float | None
    context_recall: float | None
    ragas_notes: str


def _parse_questions_from_markdown(path: Path, limit_per_tier: int | None = None) -> list[TierQuestion]:
    current_tier: str | None = None
    current_route: str | None = None
    tier_counts: dict[str, int] = defaultdict(int)
    questions: list[TierQuestion] = []

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("## ") and not line.startswith("### "):
            current_tier = None
            current_route = None
            continue
        if line.startswith("### Tier 0"):
            current_tier = "tier0"
            current_route = "llm_direct"
            continue
        if line.startswith("### Tier 1"):
            current_tier = "tier1"
            current_route = "vectorstore"
            continue
        if line.startswith("### Tier 2"):
            current_tier = "tier2"
            current_route = "multihop"
            continue
        if line.startswith("### Web Fallback"):
            current_tier = "web"
            current_route = "web_search"
            continue

        if not current_tier or not current_route:
            continue

        match = re.match(r"^\d+\.\s+(.*)$", line)
        if not match:
            continue
        if limit_per_tier is not None and tier_counts[current_tier] >= limit_per_tier:
            continue
        question = match.group(1).strip()
        if not question:
            continue
        tier_counts[current_tier] += 1
        questions.append(TierQuestion(tier=current_tier, expected_route=current_route, question=question))

    if not questions:
        raise ValueError(f"No tier questions were parsed from {path}")
    return questions


def _load_ground_truth_map(path: Path | None) -> dict[tuple[str, str], str]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"Ground-truth file not found: {path}")
    mapping: dict[tuple[str, str], str] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"tier", "question", "ground_truth"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Ground-truth CSV is missing columns: {sorted(missing)}")
        for row in reader:
            tier = str(row.get("tier", "")).strip()
            question = str(row.get("question", "")).strip()
            ground_truth = str(row.get("ground_truth", "")).strip()
            if tier and question and ground_truth:
                mapping[(tier, question)] = ground_truth
    return mapping


def _run_ingestion_for_strategy(settings: Settings) -> tuple[int, int, float]:
    start = time.perf_counter()
    documents = load_documents(
        settings.ingestion.data_dir,
        pdf_parser_preference=settings.ingestion.pdf_parser_preference,
    )
    chunk_output = chunk_documents_by_strategy(
        documents=documents,
        strategy=settings.ingestion.chunk_strategy,
        parent_chunk_size=settings.ingestion.parent_chunk_size,
        child_chunk_size=settings.ingestion.child_chunk_size,
        chunk_overlap=settings.ingestion.chunk_overlap,
        semantic_similarity_threshold=settings.ingestion.semantic_similarity_threshold,
        semantic_embedding_model=settings.models.embedding_model,
        openai_api_key=settings.openai_api_key,
    )
    indexer = PineconeIndexer(settings)
    indexer.clear_namespace()
    indexed_count = indexer.upsert_documents(chunk_output.chunk_documents)
    elapsed = time.perf_counter() - start
    return len(documents), indexed_count, elapsed


def _evaluate_queries(
    settings: Settings,
    questions: list[TierQuestion],
    ground_truth_map: dict[tuple[str, str], str],
) -> tuple[list[dict[str, Any]], float, float, float]:
    graph = AgenticRAGGraph(settings)
    records: list[dict[str, Any]] = []
    route_hits = 0
    total_retries = 0
    cache_hits = 0

    for item in questions:
        result = graph.run(item.question)
        route_match = result.route == item.expected_route
        route_hits += int(route_match)
        total_retries += int(result.retries)
        cache_hits += int(result.from_cache)
        records.append(
            {
                "tier": item.tier,
                "expected_route": item.expected_route,
                "question": item.question,
                "answer": result.answer,
                "contexts": result.retrieval_contexts,
                "predicted_route": result.route,
                "route_match": route_match,
                "retries": result.retries,
                "from_cache": result.from_cache,
                "ground_truth": ground_truth_map.get((item.tier, item.question), ""),
            }
        )

    route_accuracy = route_hits / max(1, len(records))
    avg_retries = total_retries / max(1, len(records))
    cache_hit_pct = (cache_hits / max(1, len(records))) * 100.0
    return records, route_accuracy, avg_retries, cache_hit_pct


def _try_run_ragas(records: list[dict[str, Any]]) -> tuple[dict[str, float | None], str]:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
    except Exception as exc:
        return {
            "faithfulness": None,
            "answer_relevancy": None,
            "context_precision": None,
            "context_recall": None,
        }, f"RAGAS not run ({exc})"

    ragas_rows: list[dict[str, Any]] = []
    has_ground_truth = True
    for record in records:
        row = {
            "question": record["question"],
            "answer": record["answer"],
            "contexts": record["contexts"] if record["contexts"] else [""],
        }
        gt = str(record.get("ground_truth", "")).strip()
        if gt:
            row["ground_truth"] = gt
        else:
            has_ground_truth = False
        ragas_rows.append(row)

    metrics = [faithfulness, answer_relevancy]
    metric_names = {"faithfulness", "answer_relevancy"}
    notes = "Ran faithfulness + answer_relevancy."
    if has_ground_truth:
        metrics.extend([context_precision, context_recall])
        metric_names.update({"context_precision", "context_recall"})
        notes = "Ran faithfulness + answer_relevancy + context_precision + context_recall."
    score = evaluate(Dataset.from_list(ragas_rows), metrics=metrics)
    frame = score.to_pandas()
    means: dict[str, float | None] = {}
    for metric_name in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
        if metric_name in metric_names and metric_name in frame.columns:
            values = [float(v) for v in frame[metric_name].dropna().tolist()]
            means[metric_name] = mean(values) if values else None
        else:
            means[metric_name] = None
    return means, notes


def _fmt_metric(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.4f}"


def _to_markdown_table(stats_rows: list[StrategyRunStats]) -> str:
    lines = [
        "| Strategy | Namespace | Parsed Docs | Indexed Chunks | Ingestion (s) | Route Acc | Avg Retries | Cache Hit % | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Notes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in stats_rows:
        lines.append(
            "| {strategy} | {namespace} | {loaded_docs} | {indexed_chunks} | {ingestion_seconds:.2f} | {route_accuracy:.3f} | {avg_retries:.2f} | {cache_hit_pct:.1f} | {faithfulness} | {answer_relevancy} | {context_precision} | {context_recall} | {notes} |".format(
                strategy=row.strategy,
                namespace=row.namespace,
                loaded_docs=row.loaded_docs,
                indexed_chunks=row.indexed_chunks,
                ingestion_seconds=row.ingestion_seconds,
                route_accuracy=row.route_accuracy,
                avg_retries=row.avg_retries,
                cache_hit_pct=row.cache_hit_pct,
                faithfulness=_fmt_metric(row.faithfulness),
                answer_relevancy=_fmt_metric(row.answer_relevancy),
                context_precision=_fmt_metric(row.context_precision),
                context_recall=_fmt_metric(row.context_recall),
                notes=row.ragas_notes,
            )
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run chunking-strategy ablation with optional RAGAS scoring.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to config yaml.")
    parser.add_argument(
        "--question-bank",
        type=Path,
        default=Path("evaluation/rag_pipeline_evaluation.md"),
        help="Markdown file containing tiered question lists.",
    )
    parser.add_argument(
        "--strategies",
        type=str,
        default="hierarchical",
        help="Comma-separated chunk strategies to evaluate (only 'hierarchical' is supported).",
    )
    parser.add_argument(
        "--ground-truth-csv",
        type=Path,
        default=None,
        help="Optional CSV with columns: tier,question,ground_truth.",
    )
    parser.add_argument(
        "--limit-per-tier",
        type=int,
        default=None,
        help="Optional cap of questions per tier (for faster dry runs).",
    )
    parser.add_argument(
        "--namespace-prefix",
        type=str,
        required=True,
        help="Required Pinecone namespace prefix; strategy is appended as suffix (e.g., 'abl-run1').",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("evaluation/ragas_run_results.md"),
        help="Markdown report output path.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path("evaluation/ragas_predictions.jsonl"),
        help="Raw prediction rows output path.",
    )
    args = parser.parse_args()

    strategies = [item.strip().lower() for item in args.strategies.split(",") if item.strip()]
    if not strategies:
        raise ValueError("At least one strategy is required.")
    for s in strategies:
        if s != "hierarchical":
            raise ValueError("Only hierarchical chunking is supported in this build.")
    if not args.namespace_prefix or args.namespace_prefix.strip().lower() == "default":
        raise ValueError("namespace-prefix is required and cannot be 'default' to avoid collisions.")

    questions = _parse_questions_from_markdown(args.question_bank, limit_per_tier=args.limit_per_tier)
    ground_truth_map = _load_ground_truth_map(args.ground_truth_csv)

    all_prediction_rows: list[dict[str, Any]] = []
    stats_rows: list[StrategyRunStats] = []

    for strategy in strategies:
        namespace = f"{args.namespace_prefix}-{strategy}"
        os.environ["INGESTION_CHUNK_STRATEGY"] = strategy
        os.environ["PINECONE_NAMESPACE"] = namespace

        settings = Settings.from_yaml(args.config)
        loaded_docs, indexed_chunks, ingestion_seconds = _run_ingestion_for_strategy(settings)
        records, route_accuracy, avg_retries, cache_hit_pct = _evaluate_queries(
            settings=settings,
            questions=questions,
            ground_truth_map=ground_truth_map,
        )
        metrics, ragas_notes = _try_run_ragas(records)

        for record in records:
            row = dict(record)
            row["strategy"] = strategy
            row["namespace"] = namespace
            all_prediction_rows.append(row)

        stats_rows.append(
            StrategyRunStats(
                strategy=strategy,
                namespace=namespace,
                ingestion_seconds=ingestion_seconds,
                loaded_docs=loaded_docs,
                indexed_chunks=indexed_chunks,
                route_accuracy=route_accuracy,
                avg_retries=avg_retries,
                cache_hit_pct=cache_hit_pct,
                faithfulness=metrics.get("faithfulness"),
                answer_relevancy=metrics.get("answer_relevancy"),
                context_precision=metrics.get("context_precision"),
                context_recall=metrics.get("context_recall"),
                ragas_notes=ragas_notes,
            )
        )

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)

    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for row in all_prediction_rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    report_lines = [
        "# RAGAS Chunking Ablation Results",
        "",
        f"- Query bank: `{args.question_bank}`",
        f"- Total questions evaluated per strategy: `{len(questions)}`",
        f"- Strategies: `{', '.join(strategies)}`",
        "",
        _to_markdown_table(stats_rows),
        "",
        "Raw predictions were written to:",
        f"- `{args.output_jsonl}`",
    ]
    args.output_md.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"Ablation report written to: {args.output_md}")
    print(f"Raw predictions written to: {args.output_jsonl}")


if __name__ == "__main__":
    main()
