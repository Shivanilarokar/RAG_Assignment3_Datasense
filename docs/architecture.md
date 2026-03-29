# Architecture

## Agentic RAG - LangGraph + Pinecone + Redis + LangSearch

This repository implements a production-style agentic RAG system for PDF corpora. The current live code is intentionally simpler than the earlier planner-based design: it ingests PDFs, chunks them hierarchically, embeds and stores them in Pinecone, routes each query with a structured LLM decision, retrieves evidence with a bounded corrective loop, falls back to LangSearch when retrieval fails, generates an answer, validates that answer, and caches successful responses in Redis.

This document reflects the current runtime behavior in `src/graph.py`. The live path uses direct multihop retrieval instead of a separate planner/executor split, which keeps the control flow easier to reason about.

> Core principle: cache early, retrieve with correction, verify before caching, and always terminate within a bounded retry budget.

## 1. What This Project Does

At a high level, the system has two phases:

1. Ingestion phase - load PDFs, chunk them, embed them, and index them in Pinecone.
2. Query phase - classify the query, retrieve evidence, self-correct if retrieval fails, generate an answer, validate the answer, and store good results in Redis semantic cache.

The project is designed around four practical goals:

1. Keep retrieval grounded in the uploaded corpus whenever possible.
2. Use explicit routing so simple questions do not pay the cost of retrieval.
3. Use a retry loop so weak retrieval can be rewritten instead of failing immediately.
4. Keep every path bounded so the graph terminates gracefully.

## 2. System Overview

### 2.1 Ingestion Architecture

```mermaid
flowchart LR
    A[PDF corpus in data/] --> B[main.py ingest]
    B --> C[src/ingestion/document_loader.py]
    C --> D[src/ingestion/chunker.py]
    D --> E[src/ingestion/indexer.py]
    E --> F[(Pinecone namespace)]
```

The ingestion path is intentionally linear. Documents are loaded first, then chunked, then embedded and indexed. That separation keeps each stage testable and keeps the runtime graph focused only on question answering.

### 2.2 Query Runtime Architecture

```mermaid
flowchart TD
    U[User query via CLI or app] --> C[cache_lookup]
    C -->|cache hit| H[Return cached answer]
    C -->|cache miss| R[router]

    R -->|llm_direct| D[llm_direct]
    R -->|vectorstore| V[retrieve]
    R -->|multihop| M[multi_hop_retrieve]
    R -->|web_search| W[web_search]

    V --> G[grade docs]
    M --> G
    G -->|relevant| GEN[generate]
    G -->|irrelevant and retries left| X[rewrite query]
    X --> V
    G -->|retry budget exhausted| W

    W --> GEN
    D --> S[cache_store]
    GEN -->|docs available| H1[hallucination_check]
    GEN -->|no docs| L[direct LLM fallback]
    L --> S
    H1 --> Q[quality_check]
    Q --> S
    S --> E[END]
```

This diagram is the live query flow. Notice what is not here:

1. There is no active multi-step planner node in the runtime graph.
2. There is no separate planning-and-execution branch.
3. `multi_hop_retrieve` is a retrieval mode, not a planning layer.

## 3. End-to-End Flow

### 3.1 Ingestion Flow

The command `main.py ingest` executes the ingestion pipeline:

1. `src/config.py` loads `config.yaml` and environment overrides.
2. `src/ingestion/document_loader.py` scans `data/` for PDFs and parses them.
3. `src/ingestion/chunker.py` splits the loaded text using hierarchical chunking only.
4. `src/ingestion/indexer.py` creates or validates the Pinecone index, clears the target namespace, and upserts the chunks.

Important ingestion characteristics:

1. The active build uses hierarchical chunking only.
2. `load_documents()` supports parser fallback chains and OCR fallback for scanned PDFs.
3. Each chunk is enriched with metadata such as source path, source file key, parser name, parent id, and chunk level.
4. The Pinecone namespace is cleared before fresh ingestion so the run is deterministic for that namespace.

### 3.2 Query Flow

The command `main.py ask "<question>"` or `main.py demo` executes the LangGraph runtime:

1. The graph starts at `cache_lookup`.
2. If the cache hits, the answer returns immediately and the rest of the graph is skipped.
3. If the cache misses, the router classifies the query.
4. The selected route is one of `llm_direct`, `vectorstore`, `multihop`, or `web_search`.
5. Retrieval branches gather evidence from Pinecone or LangSearch.
6. The generator synthesizes an answer from the available evidence, or falls back to direct LLM knowledge if no evidence exists.
7. Evidence-backed answers go through hallucination and quality checks before caching.
8. Router-selected direct answers are cached directly.
9. Successful answers are stored in the Redis semantic cache.

### 3.3 Corrective Loop

The most important self-correction mechanism is the retrieval retry loop:

1. Retrieve top-k chunks.
2. Grade each chunk as relevant or irrelevant with the LLM.
3. If any relevant chunks are found, stop rewriting and generate the answer.
4. If no relevant chunks are found and retries remain, rewrite the query and retry retrieval.
5. If retries are exhausted, fall back to web search.
6. If web search also returns nothing useful, answer with parametric LLM knowledge and terminate gracefully.

This is the core of the corrective RAG behavior in the project.

### 3.4 Verification and Caching

After answer generation, the graph uses two validators:

1. Hallucination check - is the answer supported by the evidence chunks?
2. Quality check - does the answer actually address the question?

The validators do not currently trigger a new retrieval rewrite loop. Their main job is to make the answer observable, gate cache storage, and expose the answer quality to callers. If you want a future version that rewrites again after a failed quality check, that would be a new graph edge.

## 4. Deep Dive: `src/graph.py`

`src/graph.py` is the orchestration layer of the entire project. It does not load PDFs and it does not embed documents. Instead, it owns runtime control flow:

1. It creates the LLM clients.
2. It creates the Pinecone retriever.
3. It creates the Redis semantic cache.
4. It wires together router, retriever, grader, rewriter, fallback, generator, and validators.
5. It compiles the LangGraph state machine.

If you want to understand the system, this is the one file to read first.

### 4.1 Agent State

The graph communicates through a `TypedDict` called `AgentState`. It is the shared state that each node reads and updates.

| Field | Meaning |
|---|---|
| `query` | Original user query. |
| `retrieval_query` | Current retrieval query, which can change after rewriting. |
| `route` | Current runtime route such as `llm_direct`, `vectorstore`, `multihop`, `web_search`, or `cache_hit`. |
| `route_reason` | Human-readable explanation for the selected route. |
| `route_confidence` | Confidence score from the router. |
| `sub_queries` | Decomposed sub-questions used by multi-hop retrieval. |
| `retries` | Number of rewrite attempts already used. |
| `max_retries` | Retry budget from config. |
| `from_cache` | True when the semantic cache produced a hit. |
| `cache_similarity` | Similarity score for the cache hit. |
| `documents` | All retrieved evidence chunks. |
| `relevant_documents` | The subset that passed document relevance grading. |
| `answer` | Final generated answer. |
| `citations` | Source citations emitted by the generator. |
| `hallucination_pass` | Result of the groundedness check. |
| `quality_pass` | Result of the answer quality check. |
| `skip_self_checks` | Signals that the answer has no evidence-backed context and should go directly to cache storage. |
| `last_failure_reason` | Most recent failure reason from grading or validation. |
The corresponding output object is `PipelineResult` in `src/models.py`. It captures the final route, answer, citations, retrieval contexts, retry count, cache hit state, and validator outcomes.

### 4.2 Node Map

| Node | Responsibility | Notes |
|---|---|---|
| `cache_lookup` | Check Redis semantic cache before doing any expensive work. | Cache hits return immediately. |
| `router` | Classify the query into one of the supported runtime routes. | Uses structured LLM output plus deterministic fallbacks. |
| `retrieve` | Run single-hop Pinecone retrieval. | Uses the corrective rewrite loop. |
| `multi_hop_retrieve` | Run multi-hop retrieval over multiple sub-queries. | This is retrieval-only, not planning. |
| `web_search` | Call LangSearch as an external fallback. | Returns web snippets as `DocumentChunk` objects. |
| `generate` | Produce a grounded answer from evidence. | Falls back to direct LLM answer if no evidence exists. |
| `llm_direct` | Answer directly without retrieval. | Cached directly. |
| `hallucination_check` | Verify grounding against evidence chunks. | Answers with evidence continue to quality checking after this node. |
| `quality_check` | Verify whether the answer actually addresses the question. | Used for vectorstore, multihop, and evidence-backed web-search answers. |
| `cache_store` | Store successful answers back into Redis. | Cache policy depends on route and validator results. |

### 4.3 Routing Logic

The router is designed to separate intent from execution.

It can choose these runtime routes:

| Route | Meaning |
|---|---|
| `llm_direct` | The question can be answered directly by the model. |
| `vectorstore` | The question needs single-hop retrieval from Pinecone. |
| `multihop` | The question needs multiple retrieval sub-queries. |
| `web_search` | The question needs current or external information from LangSearch. |
| `cache_hit` | The cache already has a sufficiently similar answer. |

The router uses a structured schema, so the output is not free-form text. It includes:

1. The selected route.
2. A short reason.
3. A confidence score.
4. Optional sub-queries.

The router also contains deterministic intent checks. Those checks are important because they prevent weak model routing from overriding obvious user intent. For example:

1. Explicit PDF or document references are biased toward vector retrieval.
2. External live-information requests are biased toward web search.
3. Simple arithmetic or trivial direct questions are biased toward `llm_direct`.
4. Multi-question prompts are promoted to `multihop`.

### 4.4 Retrieval and Rewriting

The retrieval loop is the corrective part of the graph.

The active implementation works like this:

1. Retrieve chunks from Pinecone.
2. Grade those chunks with `DocumentGraderNode`.
3. If relevant chunks exist, stop and generate an answer.
4. If no relevant chunks exist and retries remain, call `QueryRewriterNode`.
5. Retry retrieval using the rewritten query.
6. Repeat until the retry budget is exhausted.
7. If the retry budget is exhausted, fall back to LangSearch.
8. If LangSearch returns nothing, proceed with direct LLM knowledge and terminate normally.

This means the retrieval grading is not duplicated in a second independent stage. It is evaluated once per retrieval attempt as part of the retry loop. That is the correct mental model for reading the graph.

### 4.5 Multi-Hop Retrieval

`multi_hop_retrieve` is often misunderstood, so it is worth stating clearly:

1. It is not a planner.
2. It is not a separate synthesis engine.
3. It is a retrieval strategy for compound questions.

The router emits multiple sub-queries when it sees a multi-part ask. `RetrieverNode.retrieve_multi_hop()` then executes those sub-queries against Pinecone, merges the best hits, deduplicates by chunk id, and enriches child chunks with parent context when available.

In other words, the multi-hop path is "retrieve several times and merge the evidence", not "plan a multi-step workflow and then execute it".

### 4.6 Generation and Self-Checks

The generator has two modes:

1. `generate()` - grounded generation from retrieved context with citations.
2. `direct()` - direct parametric answer when there is no evidence to ground on.

The graph uses `skip_self_checks` to avoid pretending that a direct LLM answer can be validated against evidence that does not exist. If `skip_self_checks` is true, the graph goes straight to cache storage.

For retrieval-backed answers, the flow is:

1. Generate answer.
2. Hallucination check.
3. Quality check.
4. Cache store.

For direct LLM answers, the flow is:

1. Generate answer directly.
2. Cache store.

### 4.7 Termination Guarantees

The graph terminates in three ways:

1. Cache hit short-circuits the graph immediately.
2. The retry loop stops at `max_retries`.
3. `recursion_limit` in `graph.invoke()` prevents runaway graph execution.

That combination keeps the system bounded even when the model keeps producing poor retrieval rewrites.

## 5. File-by-File Guide

This section explains what each file does. The goal is to help a new reader understand the repository without having to jump around the codebase.

### 5.1 Root and Packaging Files

| File | Role |
|---|---|
| `main.py` | CLI entrypoint. Runs ingestion, query answering, and demo queries. |
| `config.yaml` | Default runtime configuration for models, Pinecone, ingestion, cache, retries, and web search. |
| `README.md` | Quick-start guide and high-level usage notes. |
| `pyproject.toml` | Project metadata and tooling configuration. |
| `setup.py` | Legacy packaging entrypoint. |
| `requirements.txt` | Runtime dependencies. |
| `requirements-evaluation.txt` | Evaluation-only dependencies for RAGAS and related tooling. |
| `uv.lock` | Locked dependency versions for reproducible installs. |

### 5.2 Core Runtime Files

| File | Role |
|---|---|
| `src/__init__.py` | Package marker. |
| `src/config.py` | Loads YAML plus environment variables into typed settings objects. Validates keys, paths, and allowed chunking/parser options. |
| `src/models.py` | Shared dataclasses and route literals. Defines the contracts used across router, retriever, generator, validators, cache, and evaluation. |
| `src/graph.py` | LangGraph orchestration and runtime control flow. This is the active brain of the system. |

Important note on `src/models.py`: it defines the active runtime contracts for routes, document chunks, pipeline results, and cache metadata. There is no separate planner/executor data model in the live build.

### 5.3 Ingestion Files

| File | Role |
|---|---|
| `src/ingestion/__init__.py` | Package marker. |
| `src/ingestion/document_loader.py` | Loads PDF files, selects parser fallback chains, detects scanned PDFs, and uses OCR when needed. |
| `src/ingestion/chunker.py` | Hierarchical chunking only. Splits documents into parent and child chunks and attaches parent context to children. |
| `src/ingestion/indexer.py` | Creates and validates the Pinecone index, clears namespaces, and upserts chunks into the vector store. |

Important note on `src/ingestion/chunker.py`: the active build uses hierarchical chunking only. Semantic chunking was removed from the live ingestion path to keep the production flow stable and the evaluation story cleaner.

### 5.4 Cache and Utility Files

| File | Role |
|---|---|
| `src/caching/__init__.py` | Package marker. |
| `src/caching/semantic_cache.py` | Redis semantic cache. Stores prior answers with embeddings and returns the nearest answer above a similarity threshold. |
| `src/utils/__init__.py` | Package marker. |
| `src/utils/logger.py` | Logging setup and noise reduction for third-party libraries. |

### 5.5 Node Files

| File | Role |
|---|---|
| `src/nodes/__init__.py` | Package marker. |
| `src/nodes/router.py` | Structured router that classifies the query into runtime routes. It uses LLM output plus deterministic overrides for explicit intent. |
| `src/nodes/retriever.py` | Pinecone retrieval layer. Supports single-hop retrieval, multi-hop retrieval, and source-file filtering when the query mentions a PDF. |
| `src/nodes/doc_grader.py` | Binary yes/no document relevance grader. Used inside the retrieval retry loop. |
| `src/nodes/query_rewriter.py` | Rewrites low-signal retrieval queries to improve precision. |
| `src/nodes/generator.py` | Grounded answer synthesis and direct LLM fallback. |
| `src/nodes/fallback.py` | LangSearch web fallback. Converts web results into `DocumentChunk` objects for the generator. |
| `src/nodes/validators.py` | Hallucination and answer-quality validation nodes. |
### 5.6 Evaluation Files

| File | Role |
|---|---|
| `evaluation/run_ragas_ablation.py` | Runs the hierarchical chunking ablation, ingests per strategy, executes tiered evaluation queries, and computes route accuracy plus optional RAGAS metrics. |
| `evaluation/rag_pipeline_evaluation.md` | Tiered question bank used by the ablation runner. Separates questions by expected route. |
| `evaluation/ground_truth_template.csv` | Optional ground-truth file for RAGAS context precision and recall. |
| `evaluation/results.md` | Human-readable evaluation notes and summary. |
| `evaluation/ragas_run_results.md` | Markdown output produced by the ablation runner. |
| `evaluation/ragas_predictions.jsonl` | Per-query prediction records produced by the ablation runner. |

Important note on `evaluation/run_ragas_ablation.py`: the current build supports only hierarchical chunking. It also requires a namespace prefix so different evaluation runs do not overwrite one another in Pinecone.

### 5.7 Test Files

| File | Role |
|---|---|
| `tests/unit/test_chunker.py` | Verifies chunking behavior. |
| `tests/unit/test_config.py` | Verifies config parsing and environment overrides. |
| `tests/unit/test_document_loader.py` | Verifies loader behavior, parser selection, and OCR-related logic. |
| `tests/unit/test_generator.py` | Verifies answer synthesis and citation behavior. |
| `tests/unit/test_graph_helpers.py` | Verifies graph helper functions and bounded control-flow behavior. |
| `tests/unit/test_retriever.py` | Verifies Pinecone retrieval and source filtering behavior. |
| `tests/unit/test_router.py` | Verifies routing decisions and deterministic overrides. |
| `tests/unit/test_semantic_cache.py` | Verifies Redis semantic cache lookup, storage, and pruning. |

These tests are useful because they encode the intended behavior of each subsystem. If something changes in the runtime graph, these are the first files to check.

### 5.8 Data Files

| File | Role |
|---|---|
| `data/Tribal_communitiesLaws_In_India.pdf` | Corpus PDF used for internal document questions. |
| `data/Project_Management_Guide.pdf` | Corpus PDF used for internal document questions. |
| `data/Priyankachoprabiography.pdf` | Corpus PDF used for internal document questions. |

## 6. Configuration and Environment

The project is configured through `config.yaml` plus environment variable overrides handled by `src/config.py`.

### 6.1 Key Runtime Defaults

| Setting | Default | Meaning |
|---|---|---|
| `models.chat_model` | `gpt-4.1-mini` | Chat model used for routing, generation, rewriting, and validation. |
| `models.grader_model` | `gpt-4.1-mini` | Model used for structured routing and grading tasks. |
| `models.embedding_model` | `text-embedding-3-large` | Embedding model used for retrieval and cache similarity. |
| `pinecone.index_name` | `rag3project` | Pinecone index name. |
| `pinecone.namespace` | `default` | Pinecone namespace for the current run. |
| `ingestion.chunk_strategy` | `hierarchical` | Active chunking strategy. |
| `ingestion.pdf_parser_preference` | `unstructured` | Preferred PDF parser. |
| `retrieval.top_k` | `8` | Number of chunks retrieved per query. |
| `runtime.max_retries` | `3` | Maximum rewrite attempts before fallback. |
| `cache.semantic.enabled` | `true` | Enables Redis semantic cache. |
| `web_search.enabled` | `true` | Enables LangSearch fallback. |

### 6.2 Important Environment Variables

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | Required for chat, grading, embeddings, and semantic cache embeddings. |
| `PINECONE_API_KEY` | Required to create and query the Pinecone index. |
| `LANGSEARCH_API_KEY` | Required to use the web fallback. |
| `REDIS_URL` | Optional direct Redis connection string for semantic cache. |
| `INGESTION_CHUNK_STRATEGY` | Overrides the ingestion strategy from config. In the current build, only `hierarchical` is allowed. |
| `INGESTION_PDF_PARSER_PREFERENCE` | Overrides the PDF parser choice. |
| `PINECONE_NAMESPACE` | Controls the namespace used for ingestion and retrieval. Important for isolated evaluation runs. |
| `RUNTIME_MAX_RETRIES` | Controls the rewrite loop budget. |
| `RETRIEVAL_TOP_K` | Controls retrieval depth. |

The runtime validates required keys eagerly. That is a good thing. It fails fast if the environment is incomplete rather than letting the pipeline fail halfway through a run.

## 7. Evaluation Workflow

The repository includes a reproducible ablation runner at `evaluation/run_ragas_ablation.py`.

The runner does four things:

1. Loads the tiered question bank from `evaluation/rag_pipeline_evaluation.md`.
2. Re-ingests the corpus into a strategy-specific Pinecone namespace.
3. Runs the live graph on each question and records the route, retries, cache hits, answer, and retrieved contexts.
4. Computes evaluation metrics and writes both Markdown and JSONL artifacts.

### 7.1 What the Evaluation Measures

The runner reports:

1. Route accuracy.
2. Average retries.
3. Cache hit percentage.
4. Faithfulness.
5. Answer relevancy.
6. Context precision when ground truth is supplied.
7. Context recall when ground truth is supplied.

The RAGAS metrics are not hard-coded into the runtime graph. They belong to the evaluation workflow and are there to compare retrieval strategies and routing quality.

### 7.2 Why Namespaces Matter

Each evaluation run uses a namespace prefix plus the strategy name. That prevents one run from overwriting another. This is especially important when you are comparing experiments or re-running an ablation after a code change.

### 7.3 Output Artifacts

The runner writes:

results.md

Those artifacts make it easy to inspect both aggregate metrics and individual failures.

## 8. How to Read the Codebase

If you are new to the repository, read it in this order:

1. `src/config.py` - understand settings and environment overrides.
2. `src/models.py` - understand the shared contracts.
3. `src/graph.py` - understand runtime orchestration.
4. `src/nodes/router.py` and `src/nodes/retriever.py` - understand the main query path.
5. `src/ingestion/document_loader.py`, `src/ingestion/chunker.py`, and `src/ingestion/indexer.py` - understand indexing.
6. `src/nodes/generator.py`, `src/nodes/validators.py`, and `src/caching/semantic_cache.py` - understand answer production, verification, and reuse.
7. `evaluation/run_ragas_ablation.py` - understand how the project is evaluated.

## 9. Operational Notes

1. `main.py ingest` clears the configured Pinecone namespace before indexing.
2. `cache_lookup` is semantic, not exact-match.
3. `llm_direct` is the low-cost route for trivial or direct questions.
4. `vectorstore` and `multihop` are the retrieval-backed routes.
5. `web_search` is the fallback for external or failed retrieval cases.
6. If retrieval yields no useful evidence, the generator falls back to parametric knowledge instead of crashing.
7. The graph is bounded by both retry count and LangGraph recursion limit, so it terminates even under poor model output.
8. The current production build uses hierarchical chunking only.

## 10. Summary

This codebase is a clean agentic RAG system with explicit routing, retrieval correction, external fallback, answer verification, and cache reuse. The live runtime is centered on `src/graph.py`, while ingestion lives in `src/ingestion/*`, persistence lives in `src/caching/*` and Pinecone, and evaluation lives under `evaluation/`.

The most important idea to carry forward is this:

1. The router chooses the path.
2. The retriever finds evidence.
3. The grader decides whether evidence is good enough.
4. The rewriter improves the query when evidence is weak.
5. LangSearch is the fallback when internal retrieval fails.
6. The generator produces the answer.
7. The validators check the answer.
8. The cache stores the successful result.

That is the complete architecture of the current project.
