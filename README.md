# Forge Hub RAG System

Forge Hub answers questions over PDFs with page-level citations. It combines BGE-M3 embeddings in pgvector with PostgreSQL full-text search, reranks candidates with BGE reranker v2-m3, and streams answers or refuses when the evidence is insufficient.

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688.svg)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Next.js-14-black.svg)](https://nextjs.org)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.5-blue.svg)](https://typescriptlang.org)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791.svg)](https://github.com/pgvector/pgvector)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Results

The following table reports the original MPNet and FlashRank baseline. The new BGE defaults were evaluated separately below.

| Evaluation | Measured result |
| :--- | :--- |
| Technical PDF retrieval, 150 labeled questions | **72.5% Recall@5** · **0.663 MRR** |
| Independent technical holdout, 50 labeled questions | **68.0% Recall@5** · **0.478 MRR** |
| Live refusal checks, 25 unanswerable questions | **25 of 25** clean refusals |

Across five retrieval configurations, **BGE-M3 with hybrid search and BGE reranking** achieved **88.85% evidence Recall@5** on 130 CPython questions and **81.82%** on 33 questions from RFC 9111 and NIST SP 330. These experiments score supporting spans separately from the chunk-level results above. See the [five-way comparison](results/RAG_RESULTS.md#encoder-and-reranker-comparison).

On [70 pairs of technical questions](results/RAG_RESULTS.md#paired-technical-questions), adding technical search terms increased the number of pairs where both phrasings retrieved the required evidence from **54 to 58**. This is a development-set result. In a separate [five-PDF check](results/RAG_RESULTS.md#full-document-checks), chat retrieved the expected passages for **8/8 direct** and **6/8 reworded** questions and refused **5/5 unsupported** questions.

An earlier [local BGE check](results/RAG_RESULTS.md#bge-evidence-checks) recovered the required fact on 11 of 12 answerable questions and refused all six unsupported questions in a fresh synthetic set.

The backend includes tenant-scoped document search, page-level citations in JSON and streaming responses, and a bounded request queue. See the [evaluation methods and public benchmark results](results/RAG_RESULTS.md).

## Architecture Overview

Naive RAG pipelines suffer from three systemic failure modes in production:
1. **Semantic Drift & Lexical Blindness:** Dense-only bi-encoders fail on exact technical identifiers, acronyms, and error codes; sparse-only BM25 fails on semantic paraphrasing.
2. **Context Distraction & Prompt Dilution:** Stuffing raw 500+ token chunks into an LLM context introduces irrelevant sentences, confusing long-context attention heads.
3. **Unchecked Hallucination on Unanswerable Queries:** Standard RAG pipelines force generation regardless of retrieved context quality, generating plausible-sounding fabrications.

Forge Hub addresses these failures with a two-stage hybrid retrieval and evidence-gated generation pipeline:

```mermaid
flowchart TD
    subgraph Ingestion ["1. Document Ingestion & Storage"]
        PDF["Technical Document (PDF)"] --> Parser["Layout & Text Extractor (pdfplumber / pypdf)"]
        Parser --> Chunker["Token-Aware Recursive Chunker\n(Max 350 tokens, 50 overlap, sentence boundaries)"]
        Chunker --> Embedder["BGE-M3 (1,024-dim normalized)"]
        Chunker --> DB_Text[("PostgreSQL 16\nGIN Index on content_tsv")]
        Embedder --> DB_Vector[("PostgreSQL 16 + pgvector\nHNSW Index (m=16, ef_c=64)")]
    end

    subgraph Stage1 ["2. Stage-1 Parallel Hybrid Retrieval"]
        Query["User Query"] --> Dense["Dense Cosine Search\n1 - (embedding <=> q_vector)"]
        Query --> Sparse["Sparse Lexical Search\nts_rank_cd(content_tsv, websearch_to_tsquery)"]
        Dense --> RRF["Reciprocal Rank Fusion (k=60)\nRRF(d) = Σ w_m / (60 + rank_m(d))"]
        Sparse --> RRF
    end

    subgraph Stage2 ["3. Stage-2 Neural Reranking & Evidence Gating"]
        RRF --> Candidates["Up to 20 candidates: top 10 fused + top 10 dense, deduplicated"]
        Dense --> Candidates
        Candidates --> Rerank["BGE reranker v2-m3\nQuery-Chunk Token Cross-Attention"]
        Rerank --> Gate{"Evidence Confidence Gate\n(Dense + Sparse + FlashRank Scores)"}
        Gate -->|Unanswerable / Out-of-Domain| Refusal["Calibrated Refusal:\n'Context insufficient to answer'"]
        Gate -->|Confidence Met| Pruner["Bounded Context Packing\nPreserve whole admitted evidence"]
    end

    subgraph Generation ["4. Attributed Generation & Streaming"]
        Pruner --> Context["Admitted Context + Exact Citations\n[Doc: file, Page: no, Chunk: id]"]
        Context --> LLM["Groq generation, with Gemini fallback when configured"]
        LLM --> Stream["SSE Token Stream (/api/chat/stream)"]
        Refusal --> Stream
    end
```

---

## Key Engineering Decisions & Trade-Offs

### 1. PostgreSQL 16 + pgvector vs. Standalone Vector Databases
* **Decision:** Consolidate relational metadata, document content, full-text indexes, and high-dimensional vector embeddings into PostgreSQL 16 with `pgvector` and `HNSW`.
* **Trade-Off:** Dedicated vector databases (Pinecone, Qdrant, Milvus) offer specialized distributed clustering for $100\text{M}+$ vectors. However, in enterprise document environments ($< 10\text{M}$ vectors), managing separate vector and relational stores introduces distributed state synchronization risks, dual authorization models, and eventual consistency lag. PostgreSQL provides single-transaction ACID guarantees, cross-table relational joins, cascading foreign keys (`ON DELETE CASCADE`), and transactional rollback on failed ingestions.

### 2. Reciprocal Rank Fusion (RRF) vs. Linear Score Summation
* **Decision:** Merge dense cosine similarity and sparse `ts_rank_cd` scores using rank-based Reciprocal Rank Fusion ($k=60$) rather than normalizing and adding raw scores:
  $$\text{RRF}(d) = \sum_{m \in M} \frac{w_m}{60 + \text{rank}_m(d)}$$
* **Trade-Off:** Dense cosine distances are bounded $[0, 1]$, whereas lexical BM25/`ts_rank_cd` scores are unbounded and sensitive to document length and term frequency. Directly combining them via weighted summation requires domain-specific score calibration that breaks when query distribution shifts. RRF relies exclusively on positional rank, guaranteeing robust, distribution-invariant fusion without manual calibration.

### 3. 350-token chunks
* **Decision:** Enforce a strict ceiling of 350 tokens (with 50-token sliding overlap) during document segmentation.
* **Trade-Off:** Forge Hub caps encoder inputs at 384 tokens for both BGE-M3 and MPNet. The chunk limit keeps each passage within this budget. Chunks count actual model tokens including special tokens, preserve source spans and split oversized units when necessary.

### 4. Stage-2 Cross-Encoder Reranking
* **Decision:** BGE reranker v2-m3 orders up to 20 hybrid candidates. FlashRank supplies the evidence scores used for refusal decisions and takes over ordering if BGE scoring fails.
* **Trade-Off:** Bi-encoders embed queries and documents independently into vector space, missing fine-grained token-level cross-interactions. Full cross-encoders provide high precision but are computationally prohibitive to run across an entire database. A two-stage pipeline restricts cross-attention evaluation to the top-20 retrieved candidates, with the quality and latency trade-off measured by the diagnostic harness.

---

### Reworded questions and conflicting sources

For some technical phrases, Forge Hub adds related terms to BGE search and ranking. For example, a question asking for values from largest to smallest also searches for descending order. The original question stays intact for keyword search, evidence checks and the answer. Quoted searches and explicit operators bypass expansion.

If two documents in the same session give different values for the same policy, chat can quote both passages and mark confidence as `AMBIGUOUS`. The comparison handles selected durations, dates, credit amounts, percentages written in words and simple opposing scientific claims. It treats equivalent durations such as 14 days and two weeks as equal. A comparison question can also surface an explicit alternative explanation without asserting that either paper is wrong.

Both response modes use the same citations and save them in chat history. These checks operate on retrieved passages. Missing evidence, different names for a subject, tables and implicit disagreements can escape detection. The absence of a warning does not establish agreement.

### Upgrading an existing index

BGE-M3 requires a fresh 1,024-dimensional index. If you have a 768-dimensional MPNet database, keep the previous model settings until you can re-ingest the PDFs into a separate database. See [database setup and model selection](scripts/DB_SETUP.md#model-selection-and-upgrades).

## Directory Structure

```text
Forge-Hub-RAG-System/
├── apps/
│   ├── backend/                     # FastAPI ASGI application
│   │   ├── app/
│   │   │   ├── chat.py              # Attributed chat & SSE streaming router
│   │   │   ├── config.py            # Environment configuration & pydantic-settings
│   │   │   ├── db.py                # asyncpg connection pool & dual-engine storage
│   │   │   ├── documents.py         # Multi-page PDF ingestion & token chunker
│   │   │   ├── embeddings.py        # SentenceTransformer embedding worker
│   │   │   ├── gating.py            # Evidence evaluator & bounded context packing
│   │   │   ├── main.py              # FastAPI app factory & lifecycle handlers
│   │   │   ├── retrieval.py         # Parallel dense + sparse hybrid RRF search
│   │   │   └── schemas.py           # Pydantic v2 domain models
│   │   ├── requirements.txt         # Supported backend dependency bounds + platform lock
│   │   └── pyproject.toml           # Pytest & tool configurations
│   └── frontend/                    # Next.js 14 App Router UI
│       ├── app/                     # React Server Components & client views
│       ├── components/              # Modular UI components (Chat, Upload, Sources)
│       └── package.json
├── scripts/
│   ├── bootstrap.sql                # PostgreSQL 16 schema, HNSW & GIN DDL
│   └── validate_db.sql              # Database verification script
├── tests/
│   ├── backend/                     # Backend unit and integration tests
│   └── rag_eval/                    # Retrieval and evaluation tooling
├── results/                         # Evaluation methods and measured results
├── docker-compose.yml               # PostgreSQL 16 + pgvector container definition
├── package.json                     # npm workspace commands
└── README.md
```

---

## Quick Start

### 1. Configure Environment
Copy the example configuration and set `FORGE_HUB_POSTGRES_PASSWORD`, the local PostgreSQL DSN and
the trusted RS256 issuer, public key and audience. Set `GROQ_API_KEY` for Groq generation and optionally
`GEMINI_API_KEY` for fallback. See the [backend setup](apps/backend/README.md)
for production migration/runtime identities and model warmup.

```bash
cp .env.example .env
```

### 2. Start PostgreSQL

```bash
docker compose up -d postgres
```

### 3. Migrate the Local Database and Launch the Backend

Apply the versioned migrations before the backend starts. For existing databases, follow the
backup and migration procedure in the [database setup guide](scripts/DB_SETUP.md).

```bash
cd apps/backend
python3.12 -m venv .venv

# On Linux/macOS:
source .venv/bin/activate
# On Windows:
.venv\Scripts\activate

# On the verified Windows/Python 3.12 platform:
pip install -r requirements.win-py312.lock
# Other platforms resolve requirements.txt and run the same verification gates.
python -m app.migrate --apply
uvicorn app.main:create_app --factory --reload --port 8000
```
* API Root: `http://localhost:8000`
* Interactive Documentation: `http://localhost:8000/docs`

### 4. Launch the frontend prototype

Run these commands from the repository root in a separate terminal.

```bash
npm ci
npm run dev --workspace @advanced-rag/frontend
```
* Frontend Interface: `http://localhost:3000`

---

## API Endpoints

Every private `/api/*` route requires a signed Bearer token and an owned, explicit session scope.
The existing prototype must adopt this contract before integration; frontend work remains deferred.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Process liveness; `/ready` separately checks readiness |
| `POST` | `/api/documents/upload` | Ingests multi-page technical PDFs, chunks at 350 tokens, and stores vectors |
| `GET` | `/api/documents` | Lists ingested documents scoped to the active session |
| `POST` | `/api/chat` | Non-streaming hybrid retrieval, evidence gating, and attributed answer synthesis |
| `POST` | `/api/chat/stream` | Server-Sent Events (SSE) streaming tokens with latency profiling metadata |
| `GET` | `/api/chat/history` | Fetches historical session turns with retrieval and generation latency metrics |
| `DELETE`| `/api/sessions/{session_id}` | Cascading deletion of session, chat history, documents, and embeddings |

---

## Verification & Testing

The test suite covers chunking boundaries, HNSW schema compatibility, Reciprocal Rank Fusion mechanics, score divergence, cross-encoder reranking, and evidence gating refusals.

Run the test suite from the repository root:
```bash
python -m pytest -q -c apps/backend/pyproject.toml tests/backend
```

Set `FORGE_HUB_TEST_DATABASE_URL` to a disposable loopback `forge_hub_test` PostgreSQL database with pgvector before running the integration suite. The tests create temporary schemas.

```bash
python -m pytest -q -c apps/backend/pyproject.toml tests/backend --run-postgres
python -m pytest -q -c apps/backend/pyproject.toml -p tests.backend.conftest tests/rag_eval --ignore=tests/rag_eval/test_regression.py --run-postgres
python -m pytest -q -c apps/backend/pyproject.toml tests/rag_eval/test_regression.py
```

Evaluation checks that depend on local labels or baselines skip when those inputs are absent. The [results page](results/RAG_RESULTS.md) lists the public data sources and reproduction commands.

---

## License

This project is licensed under the [MIT License](LICENSE).
