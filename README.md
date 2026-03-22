# Agentic RAG (LangGraph + Pinecone + Redis)

Production-style agentic RAG pipeline with:
- Cache-first query handling (Redis semantic cache)
- Structured query routing (`llm_direct`, `vectorstore`, `tier2_multihop`, `web_search`)
- Retrieval with corrective rewrite loop (max retries from config)
- Grounded generation with citations
- Hallucination and quality checks by route
- Pinecone vector store and LangSearch web fallback
- Fixed ingestion policy: `unstructured` parser + `hierarchical` chunking

## Execution Flow

Graph starts with cache lookup, then routes only on cache miss:

1. `cache_lookup`
2. Cache hit: return answer immediately (`route=cache_hit`, no router/LLM call)
3. Cache miss: `router`
4. Route branches:
   - `llm_direct`: `llm_direct -> cache_store -> END`
   - `vectorstore`: `retrieve -> generate -> hallucination_check -> quality_check -> cache_store -> END`
   - `tier2_multihop`: `multi_hop_retrieve -> generate -> hallucination_check -> quality_check -> cache_store -> END`
   - `web_search`: `web_search -> generate -> hallucination_check -> cache_store -> END`
5. Multi-question queries:
   - `router -> multi_step_plan -> multi_step_execute -> ...`

## Project Layout

- `main.py`: CLI (`ingest`, `ask`, `demo`)
- `config.yaml`: runtime settings
- `src/config.py`: dataclass-based config/env loader
- `src/graph.py`: LangGraph orchestration and flow control
- `src/ingestion/document_loader.py`: fixed unstructured PDF loading
- `src/ingestion/chunker.py`: fixed hierarchical parent-child chunking
- `src/ingestion/indexer.py`: Pinecone index creation/upsert/search
- `src/caching/semantic_cache.py`: Redis semantic cache implementation
- `src/nodes/*`: router/planner/retriever/grader/rewriter/generator/validators/fallback
- `docs/HLD.md`: high-level architecture document
- `docs/LLD.md`: low-level design document

## Fixed Ingestion Strategy

- Parser: `unstructured_hi_res` only
- Chunking: hierarchical parent-child only
- Parent context is attached to child metadata and used during retrieval generation
- Any other parser/chunk strategy value is rejected during config/loader validation

## Environment

```powershell
copy .env.example .env
```

Required:
- `OPENAI_API_KEY`
- `PINECONE_API_KEY`

Optional:
- `LANGSEARCH_API_KEY` (for web route)
- `REDIS_URL` or (`REDIS_ENDPOINT`, `REDIS_USERNAME`, `REDIS_PASSWORD`, `REDIS_DB`)
- all major `config.yaml` runtime keys can be overridden via `.env` (see `.env.example`)

## Install

```powershell
uv venv --python 3.11
.\.venv\Scripts\activate
uv pip install -r requirements.txt
```

## Run

```powershell
cd "E:\DatasenseProject\RAG_Assignment_3 Agentic_Rag"
.\.venv\Scripts\python.exe main.py ingest
.\.venv\Scripts\python.exe main.py ask "Explain adaptive RAG"
.\.venv\Scripts\python.exe main.py demo
```

## Verify Pinecone Vectors

```powershell
.\.venv\Scripts\python.exe -c "from src.config import Settings; from pinecone import Pinecone; s=Settings.from_yaml('config.yaml'); pc=Pinecone(api_key=s.pinecone_api_key); print(pc.Index(s.pinecone.index_name).describe_index_stats())"
```

`total_vector_count` should be greater than 0 after ingestion.

## Run Unit Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
