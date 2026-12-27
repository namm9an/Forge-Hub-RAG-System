# Forge Hub backend

Clients must use the authenticated API contract. The desktop workspace is maintained on the separate frontend-forgehub branch.

Use Python 3.15.3. The Windows x64 lock was verified with the local PostgreSQL integration suite.
The Python 3.14 lock is a compatibility snapshot for the same PDF parser. Full verification targets Python 3.15.3.
Other platforms resolve `requirements.txt` and run the backend tests.

```powershell
# From apps/backend on Windows
uv venv --python 3.15.3 .venv
uv pip sync --python .venv\Scripts\python.exe requirements.win-py315.lock
uv pip check --python .venv\Scripts\python.exe
.\.venv\Scripts\Activate.ps1
```

An existing Python 3.15.3 virtual environment with pip can use this command instead.

```powershell
python -m pip install -r requirements.win-py315.lock
```

Configure private environment values from the root `.env.example`. PostgreSQL and the trusted
RS256 issuer, audience and RSA public PEM are required. Never use a private signing key as the
verification key. Select `LLM_PROVIDER=groq` with `GROQ_API_KEY`, or configure Gemini or local Ollama directly.
With a Gemini key, eligible Groq errors before the first token can trigger one Gemini attempt. Without that key, a Groq HTTP 502, 503 or 504 can trigger one retry within the original deadline. Quota rejections are never retried on Groq. An interrupted stream cannot switch providers after output starts.
The chosen account/login provider, MFA/recovery and key-rotation integration remain separate open gates.

Schema upgrades use reviewed migration credentials, with an operator backup/rollback plan:

```powershell
python -m app.migrate --apply
```

Do not run that command on an existing database merely to try the app. Local automated tests use
an independent disposable database. The raw bootstrap SQL alone does not record migration versions.
Production uses a dedicated restricted runtime login, the operator-only `scripts/runtime_role.sql`
permission role and `RUN_MIGRATIONS=false`; it must not use the migration/owner login.
See [database setup](../../scripts/DB_SETUP.md).

```powershell
# Direct local service; no forwarded headers are trusted in this example.
python -m uvicorn app.main:create_app --factory --http h11 --no-proxy-headers --port 8000
```

Startup checks schema versions, checks production runtime privileges and exercises actual encoder
and neural reranker inference before becoming ready. Prepare/download model assets in a controlled
environment before deployment. `/health` is process liveness; `/ready` is dependency readiness.
Memory mode is explicit development/test-only and never reports durable production readiness.

Every private API requires `Authorization: Bearer <token>`. Identity is the exact signed issuer+subject;
caller email/user/IP headers are not credentials. Session IDs must be explicit and owned. Upload
accepts matching query/form/header scopes and rejects conflicts. Deletion, history, search, stats,
embedding repair and cleanup follow the same ownership rules. Session inactivity expires its data.

Production requires explicit `ALLOWED_HOSTS` and browser origins. A reverse proxy must restrict
direct backend access and trust forwarding headers only from known hops. TLS, HTTP/2 reset budgets,
shared-cache behavior and ingress fairness require checks on the actual deployed chain.

From the repository root, run `python -m pytest -q -c apps/backend/pyproject.toml tests/backend`
for the offline suite. To run PostgreSQL checks, set `FORGE_HUB_TEST_DATABASE_URL` to a disposable
loopback `forge_hub_test` database with pgvector, then add `--run-postgres`.
See the [evaluation results](../../results/RESULTS.md) for the RAG benchmarks.

## Embedding hardware

BGE-M3 and Qwen3-Reranker-0.6B select devices automatically. Qwen scores both passages and sentence windows. Set `HF_HUB_CACHE` before launching Python for a custom model cache. Set `MULTI_HOP=false` to disable title expansion and joint selection for chat.

On Windows the backend loads model weights sequentially to limit peak I/O pressure. Set `HF_DEACTIVATE_ASYNC_LOAD=0` in the process environment to opt into parallel loading.

A failed inference returns HTTP 503. The service has no fallback ranking model. See [model selection and upgrades](../../scripts/DB_SETUP.md#model-selection-and-upgrades)
before using a 768-dimensional MPNet database. Set `EMBEDDING_DEVICE=cpu` or
`EMBEDDING_DEVICE=cuda` to pin it. CUDA requires a CUDA-enabled PyTorch runtime. On a
four-core local machine, `EMBEDDING_CPU_THREADS=4` with `EMBEDDING_WORKERS=1`
lets one embedding job use four PyTorch threads at a time.
