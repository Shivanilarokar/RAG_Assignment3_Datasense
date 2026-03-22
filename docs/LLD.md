# Low-Level Design (LLD)

## 1. Entry Points

### `main.py`
- `run_ingestion(settings)`
  - Load docs -> chunk -> clear namespace -> upsert chunks.
- `run_query(settings, query)`
  - Execute graph and print route, retries, checks, step breakdown, citations.
- `run_demo(settings)`
  - Runs sample queries across route branches.

## 2. Configuration Contracts

### `src/config.py`
- Dataclasses:
  - `AppSettings`, `ModelSettings`, `PineconeSettings`, `IngestionSettings`
  - `RetrievalSettings` (`top_k` only)
  - `SemanticCacheSettings`, `RuntimeSettings`, `WebSearchSettings`, `Settings`
- `Settings.from_yaml()`
  - Loads YAML.
  - Applies `.env` override for matching runtime keys.
  - Validates required keys (`OPENAI_API_KEY`, `PINECONE_API_KEY`).
  - Resolves Redis URL via `resolve_redis_url()`.
- `resolve_redis_url()`
  - Priority:
    1) `REDIS_URL`
    2) split vars (`REDIS_ENDPOINT`, `REDIS_USERNAME`, `REDIS_PASSWORD`, `REDIS_DB`)
    3) YAML default.

## 3. Domain Models

### `src/models.py`
- `RouteName`:
  - `llm_direct | vectorstore | tier2_multihop | web_search`
- `FinalRouteName`:
  - `RouteName | cache_hit`
- Dataclasses:
  - `RouteDecision`, `PlannedStep`, `StepResult`
  - `DocumentChunk`, `DocumentGrade`
  - `ValidationDecision`, `CacheHit`, `PipelineResult`

## 4. Ingestion Internals

### `src/ingestion/document_loader.py`
- `load_documents(data_dir, pdf_parser_preference)`
  - Discovers PDFs recursively.
  - Uses fixed parser: `unstructured_hi_res`.
  - Drops empty parsed pages.
  - Adds metadata (`source`, `source_file`, `source_file_key`, `pdf_parser`).
- Parser implementation:
  - `UnstructuredPDFLoader` (`strategy="hi_res"`).

### `src/ingestion/chunker.py`
- `chunk_documents_by_strategy(...)`
  - Accepts only `hierarchical`.
- Hierarchical:
  - parent splitter + child splitter.
  - propagates `parent_id`.
  - stores `parent_text` on child chunks for retrieval-time enrichment.

### `src/ingestion/indexer.py`
- `PineconeIndexer`
  - Ensures index exists.
  - Adds docs.
  - Clears namespace.
  - Similarity search with optional metadata filter.
- Compatibility-safe imports for Pinecone/langchain-pinecone versions.

## 5. Runtime Graph Internals

### `src/graph.py`

State object: `AgentState` (TypedDict) carries query, route, docs, retries, answer, checks, cache flags, and step traces.

Major methods:
- `_cache_lookup` / `_after_cache_lookup`
  - cache-first path.
- `_route_query` / `_after_router`
  - route selection and branch handoff.
- `_multi_step_plan`
  - planner decomposition.
- `_reroute_planned_steps`
  - per-step routing refinement.
- `_multi_step_execute`
  - executes each step and synthesizes one final answer.
- `_retrieve_with_rewrite_loop`
  - corrective RAG loop:
    - retrieve -> grade
    - rewrite and retry if all irrelevant
    - bounded by max retries.
- `_web_search`
  - web fallback if enabled.
- `_generate`
  - grounded answer from docs, or safe direct fallback.
- `_hallucination_check` / `_quality_check`
  - LLM-as-judge gates.
- `_cache_store`
  - stores only answers that satisfy route-specific policy.

Utility helpers:
- `_query_prefers_internal_sources`
- `_should_cache_answer`
- `_should_use_multi_step_plan`
- `_resolve_step_route`

## 6. Node-Level Behavior

### `src/nodes/router.py`
- Structured output schema for route decision.
- **LLM-first routing** with a stronger policy prompt and explicit tool mapping.
- Deterministic fallback guardrails for hard intents:
  - explicit internal docs -> `vectorstore`
  - explicit latest/live web intent -> `web_search`
  - explicit compare/synthesize multi-hop patterns -> `tier2_multihop`
  - trivial math -> `llm_direct`
- Sub-query normalization and heuristic splitting fallback.

### `src/nodes/query_planner.py`
- Structured output plan:
  - `decomposition_needed`, `synthesis_goal`, `steps`.
- If planner under-splits:
  - heuristic decomposition by connectors/question boundaries
  - enumeration expansion (`Explain A, B, and C`)
  - source context attachment for PDF-anchored queries
  - per-step route inference fallback.

### `src/nodes/retriever.py`
- Regular retrieval and multi-hop retrieval.
- Source-hint extraction from query for metadata-filtered Pinecone search.
- Compatibility fallback for old indexes lacking source metadata key.
- Child-chunk results are enriched with parent-context chunks when `parent_text` is present.

### `src/nodes/doc_grader.py`
- Per-chunk LLM relevance grading (`yes/no`) with confidence and reason.

### `src/nodes/query_rewriter.py`
- LLM rewrites failed retrieval query using failure reason.

### `src/nodes/fallback.py`
- Calls LangSearch API and maps results into `DocumentChunk`.

### `src/nodes/generator.py`
- `generate()` for grounded RAG answers.
- `direct()` for no-retrieval path.
- `synthesize_multi_step()` merges step outputs into final response.
- `_build_context()` creates source-indexed evidence context and citation list.

### `src/nodes/validators.py`
- Hallucination check: answer grounded in evidence?
- Quality check: answer actually addresses user question?

## 7. Caching Internals

### `src/caching/semantic_cache.py`
- Redis data model:
  - per-entry hash for query/answer/citations/embedding
  - sorted set index by timestamp
- `lookup()`
  - computes cosine similarity between incoming query embedding and cached embeddings.
- `store()`
  - adds entry with TTL and prunes overflow beyond `max_entries`.

### `src/caching/checkredisconnection.py`
- Utility health test for Redis connectivity and read/write verification.

## 8. Test Coverage

Unit tests validate:
- router intent overrides
- query planner decomposition behavior
- retriever source-filter behavior
- semantic cache hit/miss/prune
- chunking metadata correctness
- loader parser fallback behavior
- graph helper decision policies
- citation dedupe behavior
