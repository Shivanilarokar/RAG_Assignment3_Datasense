# High-Level Design (HLD)

## 1. Purpose

This project implements a production-style **Agentic RAG** system using:
- **LangGraph** for orchestration
- **LangChain** for model/vector integrations
- **Pinecone** for vector retrieval
- **Redis** for semantic caching
- **LangSearch** for web fallback

It supports:
- Tier-0 `llm_direct`
- Tier-1 `vectorstore`
- Tier-2 `tier2_multihop`
- `web_search` fallback

## 2. System Context

External dependencies:
- OpenAI API (chat + embeddings)
- Pinecone (vector index)
- Redis (semantic cache)
- LangSearch (web results)

Primary interfaces:
- CLI ingestion: `python main.py ingest`
- CLI query: `python main.py ask "<query>"`
- CLI demo: `python main.py demo`

## 3. Core Architectural Layers

1. **Configuration Layer**
   - `src/config.py`
   - Merges `config.yaml` defaults with `.env` overrides.

2. **Ingestion Layer**
   - `src/ingestion/document_loader.py`
   - `src/ingestion/chunker.py`
   - `src/ingestion/indexer.py`
   - Fixed policy: unstructured parser + hierarchical chunking.

3. **Orchestration Layer**
   - `src/graph.py`
   - LangGraph state machine with route-aware branches and retry loop.

4. **Decision/Execution Node Layer**
   - `src/nodes/*` (router/planner/retriever/grader/rewriter/fallback/generator/validators)

5. **Caching Layer**
   - `src/caching/semantic_cache.py`
   - Cache-first query behavior.

## 4. End-to-End Runtime Flow

1. Query enters graph.
2. Semantic cache lookup.
3. On miss, router classifies route.
4. For compound asks, planner decomposes into sub-queries.
5. Each step is routed and executed independently.
6. Retrieval path runs grading + rewrite loop (bounded retries).
7. Fallback web search if retrieval fails and query is not internal-only.
8. Generator builds grounded answer + citations.
9. Hallucination/quality checks validate output.
10. Valid answer stored in semantic cache.

## 5. Design Decisions

1. **Two route type aliases**
   - `RouteName`: route classes router can emit.
   - `FinalRouteName`: includes runtime terminal `cache_hit`.
   - This separates decision-time routes from final observed outcomes.

2. **LLM-first router with deterministic guardrails**
   - LLM handles nuanced intent.
   - Deterministic fallback prevents high-cost misrouting on explicit intents.

3. **No reranking stage**
   - Retrieved chunks are passed directly to relevance grading.
   - This reduces model/dependency overhead and startup issues.

4. **YAML + ENV parity**
   - Every major YAML key has matching `.env` override variable.
   - Supports stable defaults and environment-specific deployment overrides.

## 6. Scalability & Reliability Controls

- Bounded loop (`runtime.max_retries`)
- Source-hint metadata filtering for PDF-specific questions
- Structured LLM outputs for router/planner/grader/validators
- Cache pruning and TTL to bound memory growth
- Namespace-based Pinecone ingestion reset for clean indexing runs
