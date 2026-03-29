# Agentic RAG for PDF Corpora

LangGraph + Pinecone + Redis + LangSearch

This project is a production-style Agentic RAG pipeline for PDF knowledge bases. It ingests documents, chunks them hierarchically, embeds and stores them in Pinecone, routes each query with structured LLM output, self-corrects weak retrieval with a bounded rewrite loop, falls back to LangSearch when internal retrieval is not enough, verifies the answer, and caches successful responses in Redis.

> Core principle: cache early, retrieve with correction, verify before caching, and always terminate within a bounded retry budget.

## What This Project Does

At a glance, the system does four things well:

- Loads PDFs from `data/` and parses scanned or text-based documents robustly.
- Indexes the corpus into Pinecone using hierarchical parent-child chunking only.
- Routes every query into the right path: `llm_direct`, `vectorstore`, `multihop`, or `web_search`.
- Validates and caches answers so good responses become cheaper and faster over time.

## Architecture At A Glance

```mermaid
flowchart TD
    U[User query] --> A[cache_lookup]
    A -->|cache hit| H[Return cached answer]
    A -->|cache miss| R[router]

    R -->|llm_direct| D[llm_direct]
    R -->|vectorstore| V[retrieve]
    R -->|multihop| M[multi_hop_retrieve]
    R -->|web_search| W[web_search]

    V --> G[generate]
    M --> G
    W --> G

    G -->|evidence-backed| H1[hallucination_check]
    G -->|no docs| L[direct LLM fallback]

    H1 --> Q[quality_check]
    Q --> S[cache_store]
    D --> S
    L --> S
    S --> E[END]
```

The retrieval retry loop lives inside `retrieve` and `multi_hop_retrieve`. It is intentionally kept inside the node so the top-level graph stays readable.

## Why This Design Works

- Intent first: the router decides whether the query is direct, internal, multi-hop, or external.
- Correction first: retrieval is allowed to fail and rewrite before giving up.
- Verification first: grounded answers are checked before being cached.
- Bounded execution: retry count and LangGraph recursion limits prevent runaway loops.
- Reuse first: Redis semantic cache avoids repeating expensive work.

## Runtime Behavior

| Route | What Happens |
|---|---|
| `llm_direct` | Answer directly with the LLM and store the result in cache. |
| `vectorstore` | Retrieve from Pinecone, grade docs, rewrite on failure, generate a grounded answer, then validate and cache. |
| `multihop` | Decompose into multiple retrieval sub-queries, gather evidence from Pinecone, generate a grounded answer, then validate and cache. |
| `web_search` | Use LangSearch for external evidence; if results exist, validate them; if not, fall back to direct LLM knowledge and cache the answer. |
| `cache_hit` | Return the Redis cached answer immediately. |

Key runtime rules:

- `llm_direct` goes straight to `cache_store`.
- Retrieval-backed answers go through hallucination and quality checks.
- `web_search` answers with evidence go through hallucination and quality checks.
- The retry budget is capped by `runtime.max_retries` in `config.yaml`.
- The live build uses hierarchical chunking only.

## Ingestion Pipeline

The ingestion path is linear and deterministic:

1. `main.py ingest` loads settings from `config.yaml` plus `.env` overrides.
2. `src/ingestion/document_loader.py` scans `data/` for PDF files.
3. The loader applies parser fallback chains and OCR fallback for scanned PDFs.
4. `src/ingestion/chunker.py` splits the documents into hierarchical parent and child chunks.
5. `src/ingestion/indexer.py` clears the configured Pinecone namespace and upserts the new chunks.

Important ingestion details:

- The current production build uses hierarchical chunking only.
- OCR is available for scanned PDFs, and all pages are attempted unless capped by env settings.
- Each chunk carries metadata such as source path, parser name, parent id, chunk level, and source file key.
- The Pinecone namespace is cleared before ingestion so each run is reproducible.

## Tech Stack

| Layer | Tools |
|---|---|
| Orchestration | LangGraph |
| LLM and embeddings | OpenAI via LangChain |
| Vector store | Pinecone |
| Cache | Redis semantic cache |
| Web fallback | LangSearch |
| PDF parsing | `unstructured`, PyMuPDF, `pypdf`, RapidOCR, Pillow |
| Evaluation | RAGAS, `datasets`, `pandas` |
| Tooling | `uv`, `pytest`, `python-dotenv`, `pyyaml`, `numpy` |

## Repository Map

| Path | Purpose |
|---|---|
| `main.py` | CLI entrypoint for ingestion, asking questions, and demo runs. |
| `config.yaml` | Default runtime settings. |
| `src/config.py` | Loads YAML and environment overrides into typed settings objects. |
| `src/models.py` | Shared dataclasses and route contracts. |
| `src/graph.py` | The live LangGraph runtime and control flow. |
| `src/ingestion/document_loader.py` | PDF loader with parser fallback and OCR support. |
| `src/ingestion/chunker.py` | Hierarchical chunking logic. |
| `src/ingestion/indexer.py` | Pinecone index creation, namespace clearing, and upsert logic. |
| `src/nodes/router.py` | Structured route classifier. |
| `src/nodes/retriever.py` | Pinecone retrieval and multi-hop retrieval. |
| `src/nodes/doc_grader.py` | Binary relevance grading. |
| `src/nodes/query_rewriter.py` | Retrieval query rewriting. |
| `src/nodes/generator.py` | Grounded answer generation and direct fallback. |
| `src/nodes/fallback.py` | LangSearch wrapper. |
| `src/nodes/validators.py` | Hallucination and quality validators. |
| `src/caching/semantic_cache.py` | Redis semantic cache implementation. |
| `evaluation/run_ragas_ablation.py` | Hierarchical ablation runner with optional RAGAS scoring. |
| `docs/architecture.md` | Deep architecture reference. |
| `evaluation/rag_pipeline_evaluation.md` | Tiered evaluation question bank and RAGAS plan. |

## How To Run The Project End To End

### 1) Prerequisites

- Python 3.11 or newer
- `uv` installed
- OpenAI API key
- Pinecone API key
- LangSearch API key if you want the web fallback route
- Redis connection details if you want semantic cache persistence beyond local defaults

### 2) Create Your Environment File

Copy the template and fill the secrets:

```powershell
copy .env.example .env
```

Required values in `.env`:

- `OPENAI_API_KEY`
- `PINECONE_API_KEY`

Optional but recommended:

- `LANGSEARCH_API_KEY`
- `REDIS_URL` or split Redis fields
- `PINECONE_NAMESPACE`

### 3) Create The Virtual Environment

```powershell
uv venv --python 3.11
.\.venv\Scripts\activate
```

### 4) Install Runtime Dependencies

```powershell
uv pip install -r requirements.txt
```

### 5) Ingest The PDF Corpus

```powershell
.\.venv\Scripts\python.exe main.py ingest
```

This loads the PDFs, chunks them, embeds them, and writes them into Pinecone under the configured namespace.

### 6) Ask A Question

```powershell
.\.venv\Scripts\python.exe main.py ask "Explain adaptive RAG"
```

### 7) Run The Demo

```powershell
.\.venv\Scripts\python.exe main.py demo
```

The demo is useful when you want to see the different branches of the runtime in one place.

### 8) Run The Test Suite

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

### 9) Run The Evaluation / Ablation Pipeline

Install the evaluation-only packages:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-evaluation.txt
```

Run the hierarchical ablation with a unique namespace prefix:

```powershell
.\.venv\Scripts\python.exe evaluation/run_ragas_ablation.py --strategies hierarchical --namespace-prefix run1
```

Optional additions:

- Add `--limit-per-tier 5` for a faster dry run.
- Add `--ground-truth-csv evaluation/ground_truth_template.csv` to compute context precision and context recall.

## Configuration Cheatsheet

| Setting | Default | What It Controls |
|---|---|---|
| `ingestion.chunk_strategy` | `hierarchical` | Chunking strategy for ingestion. The live build only allows hierarchical. |
| `ingestion.pdf_parser_preference` | `unstructured` | Preferred PDF parser. |
| `runtime.max_retries` | `3` | Rewrite loop budget before fallback. |
| `retrieval.top_k` | `8` | Number of chunks fetched per retrieval. |
| `web_search.enabled` | `true` | Enables LangSearch fallback. |
| `cache.semantic.enabled` | `true` | Enables Redis semantic cache. |
| `pinecone.namespace` | `default` | Pinecone namespace used for ingestion and retrieval. |

Important environment variables:

- `OPENAI_API_KEY`
- `PINECONE_API_KEY`
- `LANGSEARCH_API_KEY`
- `REDIS_URL`
- `INGESTION_CHUNK_STRATEGY`
- `INGESTION_PDF_PARSER_PREFERENCE`
- `PINECONE_NAMESPACE`
- `RUNTIME_MAX_RETRIES`
- `RETRIEVAL_TOP_K`

## Example Queries

Try these to exercise the different routes:

- `What is 2 + 2?` -> `llm_direct`
- `According to Project_Management_Guide.pdf, explain project lifecycle and risk analysis.` -> `multihop`
- `Explain the tribal communities laws in India from the PDF.` -> `vectorstore`
- `Find the latest AI agent news today.` -> `web_search`

## Evaluation Output

The evaluation workflow writes human-readable and machine-readable outputs under `evaluation/`.

- `evaluation/results.md`
- `evaluation/ragas_run_results.md`
- `evaluation/ragas_predictions.jsonl`

The current build is hierarchical-only, so the ablation runner compares runs under that ingestion strategy and computes optional RAGAS metrics.

## Troubleshooting

- If `OPENAI_API_KEY` is missing or invalid, `src/config.py` fails fast.
- If `PINECONE_API_KEY` is missing, ingestion and retrieval cannot start.
- If LangSearch is disabled or the key is missing, the web route will be unavailable.
- If ingestion finds no PDFs, check `INGESTION_DATA_DIR` and the `data/` folder.
- If you re-run ingestion with a different namespace, remember that Pinecone is namespace-scoped.
- If evaluation appears to reuse old results, give each run a unique `--namespace-prefix`.

## Further Reading

- [docs/architecture.md](docs/architecture.md)
- [evaluation/rag_pipeline_evaluation.md](evaluation/rag_pipeline_evaluation.md)

## Connect

Built by [Shivani Larokar](https://www.linkedin.com/in/shivanilarokar/)
