# Forge Hub RAG System

Forge Hub answers questions over PDFs with page-level citations. It combines BGE-M3 embeddings in pgvector with PostgreSQL full-text search, reranks candidates with Qwen3-Reranker-0.6B, and streams answers or refuses when the evidence is insufficient.

[![Python](https://img.shields.io/badge/Python-3.15.3-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.168.3%2B-009688.svg)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Next.js-14-black.svg)](https://nextjs.org)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.5-blue.svg)](https://typescriptlang.org)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-19%20%2B%20pgvector-336791.svg)](https://github.com/pgvector/pgvector)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Results

Forge Hub retrieved all required evidence in the first five passages for **183 of 200 HotpotQA questions (91.5%)**, up from 171/200 on the same subset. The retriever found the required evidence somewhere in the candidate pool for 194 questions. Eleven of those lost a required passage during ranking or selection.

The selected BGE-M3 and Qwen3 pair also recovered complete evidence for **53 of 56** questions in a separate model comparison. These scores measure retrieval. Generated answers can still misstate an otherwise correctly cited fact.

[Six findings and trade-offs](results/RESULTS.md) · [Evaluation methodology](methodology/METHODOLOGY.md)

## Architecture Overview

Forge Hub combines exact keyword matches with semantic search. It checks whether the retrieved passages support an answer before sending them to the generation model.

```mermaid
flowchart TD
    subgraph Ingestion ["1. Document Ingestion & Storage"]
        PDF["Technical Document (PDF)"] --> Parser["Layout & Text Extractor (pdfplumber / pypdf)"]
        Parser --> Chunker["Token-Aware Recursive Chunker\n(Max 350 tokens, 50 overlap, sentence boundaries)"]
        Chunker --> Embedder["BGE-M3 (1,024-dim normalized)"]
        Chunker --> DB_Text[("PostgreSQL 19\nGIN Index on content_tsv")]
        Embedder --> DB_Vector[("PostgreSQL 19 + pgvector\nHNSW Index (m=16, ef_c=64)")]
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
        Candidates --> Links["Explicit title links and one optional bridge lookup"]
        Links --> Rerank["Qwen3-Reranker-0.6B\nQuery and passage relevance"]
        Rerank --> Joint["Deduplication and joint evidence selection"]
        Joint --> Gate{"Evidence Confidence Gate\n(Dense + Sparse + Qwen3 Scores)"}
        Gate -->|Unanswerable / Out-of-Domain| Refusal["Calibrated Refusal:\n'Context insufficient to answer'"]
        Gate -->|Confidence Met| Pruner["Bounded Context Packing\nPreserve whole admitted evidence"]
    end

    subgraph Generation ["4. Attributed Generation & Streaming"]
        Pruner --> Context["Admitted Context + Exact Citations\n[Doc: file, Page: no, Chunk: id]"]
        Context --> LLM["Configured generation provider or cited excerpts"]
        LLM --> Stream["SSE Token Stream (/api/chat/stream)"]
        Refusal --> Stream
    end
```

---

## Engineering decisions

- **PostgreSQL and pgvector** keep document ownership, text, and vectors in one database. An upload can roll back all three together.
- **Hybrid search** finds exact identifiers and paraphrases. Reciprocal rank fusion combines result positions because keyword and vector scores use different scales.
- **350-token chunks** with up to 50 tokens of overlap leave room within the 384-token encoder input limit.
- **Multi-hop chat** uses unambiguous title references within the nearest 2,048 passages in the current PostgreSQL session. A missing target can trigger one extra vector search. For five-result questions, a linked source at ranks 6–12 can fill the last slot if no link is already present. Explicit document comparisons retain document diversity. Set `MULTI_HOP=false` for the baseline.
- **Qwen3 reranking** orders the candidate pool (20 by default). Expanded terms can change the order. Evidence checks score the original search text and require support in the passage. A failed reranker makes the service unavailable.

### Reworded questions and conflicting sources

For some technical phrases, Forge Hub adds related terms to dense search and reranking. For example, a question asking for values from largest to smallest also searches for descending order. The original question stays intact for keyword search, evidence checks and the answer. Quoted searches and explicit operators bypass expansion.

If two documents in the same session give different values for the same policy, chat can quote both passages and mark confidence as `AMBIGUOUS`. The comparison handles selected durations, dates, credit amounts, percentages written in words and simple opposing scientific claims. It treats equivalent durations such as 14 days and two weeks as equal. A comparison question can also surface an explicit alternative explanation without asserting that either paper is wrong.

Both response modes check citation identity and explicit storage amounts. Before saving a completed turn, the server checks that the session and referenced documents still exist. A concurrent deletion can interrupt a stream after some tokens have been displayed. These checks operate on retrieved passages. Missing evidence, different names for a subject, tables and implicit disagreements can escape detection. The absence of a warning does not establish agreement.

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
│   ├── bootstrap.sql                # PostgreSQL 19 schema, HNSW & GIN DDL
│   └── validate_db.sql              # Database verification script
├── tests/
│   └── backend/                     # Unit, integration and retrieval regression tests
├── methodology/                     # Evaluation design, metrics and limitations
├── results/                         # Six findings and measured trade-offs
├── docker-compose.yml               # PostgreSQL 19 + pgvector container definition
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
# On Linux/macOS with Python 3.15.3
python3.15 -m venv .venv
source .venv/bin/activate
# On Windows with uv
uv venv --python 3.15.3 --seed .venv
.\.venv\Scripts\Activate.ps1

# On the target Windows/Python 3.15.3 platform:
python -m pip install -r requirements.win-py315.lock
# Other platforms resolve requirements.txt and run the same verification gates.
python -m app.migrate --apply
uvicorn app.main:create_app --factory --reload --port 8000
```
* API Root: `http://localhost:8000`
* Interactive Documentation: `http://localhost:8000/docs`

### 4. Launch the frontend prototype

The separate [frontend-forgehub branch](https://github.com/namm9an/Forge-Hub-RAG-System/tree/frontend-forgehub) contains the newer desktop checkpoint. The commands below refer to this branch’s prototype.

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

Run the offline suite from the repository root.
```bash
python -m pytest -q -c apps/backend/pyproject.toml tests/backend
```

Set `FORGE_HUB_TEST_DATABASE_URL` to a disposable loopback `forge_hub_test` PostgreSQL database with pgvector before running the integration suite. The tests create temporary schemas.

```bash
python -m pytest -q -c apps/backend/pyproject.toml tests/backend --run-postgres --run-protocol
```

The protocol tests start a temporary loopback server. Neural retrieval tests use cached BGE-M3 and Qwen3-Reranker-0.6B weights. Run with `-rs` to see skipped checks. Synthetic PDFs are created in memory. No benchmark downloads or private labels are required.

---

## License

This project is licensed under the [MIT License](LICENSE).
