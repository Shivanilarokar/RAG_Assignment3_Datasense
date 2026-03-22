# Architecture (LangGraph + LangChain + Pinecone)

## Flow

1. **Semantic cache lookup**
   - Hit: return cached answer directly.
   - Miss: continue to router.
2. **Adaptive router**
   - Chooses `llm_direct`, `vectorstore`, `tier2_multihop`, or `web_search`.
   - For compound queries, planner decomposes into multiple sub-questions and routes each step independently.
   - If router LLM misses decomposition, heuristic splitting promotes to `tier2_multihop`.
3. **Corrective loop**
   - Retrieve documents from Pinecone.
   - Grade relevance per chunk.
   - If irrelevant: rewrite query and retry (bounded by `runtime.max_retries`).
   - If still irrelevant: transition to `web_search`.
4. **Generation**
   - Generate grounded answer with citations.
5. **Self-RAG checks**
   - Hallucination validator.
   - Answer-quality validator (non-web routes).
6. **Cache store**
   - Store successful answer in Redis semantic cache.

## Core Modules

- `src/graph.py`
  - LangGraph state machine and edge routing.
- `src/ingestion/document_loader.py`
  - Fixed `UnstructuredPDFLoader` parser (`unstructured_hi_res`) for all PDFs.
- `src/ingestion/chunker.py`
  - Fixed hierarchical parent-child chunking strategy.
- `src/ingestion/indexer.py`
  - Pinecone index management + LangChain vector store integration.
- `src/nodes/*`
  - Router, query planner, retriever, grader, rewriter, fallback, generator, validators.
- `src/caching/semantic_cache.py`
  - Redis-backed cosine-similarity semantic cache.
- `src/models.py`
  - Dataclasses for decisions, chunks, validations, and final result.
- `src/config.py`
  - Dataclass-driven configuration parsing.

## Reliability Controls

- Bounded retries (`runtime.max_retries`)
- Structured LLM outputs for critical decisions
- Fallback path when retrieval quality is low
- Type-safe dataclasses across components

## Ingestion Policy

- `ingestion.chunk_strategy` is fixed to `hierarchical`.
- `ingestion.pdf_parser_preference` is fixed to `unstructured`.
