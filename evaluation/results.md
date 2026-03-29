# Historical RAGAS Evaluation Notes

This file records an older ablation run from before the codebase was simplified to hierarchical chunking only.
The live build no longer supports semantic chunking, so treat the semantic row below as historical reference only.

Run parameters:
- Queries per tier: 3 (12 total)
- OCR pages per PDF: 2, OCR DPI: 90
- Namespaces: `abl-ragas-hierarchical`, `abl-ragas-semantic`
- Metrics computed: faithfulness, answer relevancy (no ground-truth provided, so context precision/recall unavailable)

| Strategy | Namespace | Parsed Docs | Indexed Chunks | Ingestion (s) | Route Acc | Avg Retries | Cache Hit % | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| hierarchical | abl-ragas-hierarchical | 5 | 21 | 71.55 | 0.750 | 0.00 | 25.0 | 0.7448 | 0.6375 | N/A | N/A | Ran faithfulness + answer_relevancy (no ground truth). |
| semantic | abl-ragas-semantic | 5 | 36 | 97.74 | 0.083 | 0.00 | 91.7 | 0.4176 | 0.6365 | N/A | N/A | Ran faithfulness + answer_relevancy (no ground truth). |
