# Database setup

Use PostgreSQL 19 with `pgvector` 1.0.0 and `pgcrypto`, Python 3.15.3 with the backend dependencies, and
`psql` for permission provisioning and the database smoke check. See the [backend setup](../apps/backend/README.md)
for the dependency lock and model readiness requirements.

## Chat history pagination

Fresh databases include a composite index for history ordered by session, timestamp and message ID.
For an existing database, run the following statement as the table owner in a separate autocommit
session after checking the schema and backup. PostgreSQL builds the index concurrently so writes can
continue. The transaction-based migrator cannot run this operation. Check that the index is valid
after an interruption before retrying.

```sql
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_history_page
    ON chat_history(session_id, created_at DESC, id DESC);
SELECT indisvalid FROM pg_index WHERE indexrelid = 'idx_history_page'::regclass;
```

A missing index affects query cost only. To undo this addition, run
`DROP INDEX CONCURRENTLY IF EXISTS idx_history_page` outside a transaction.

## Existing PostgreSQL 16 installations

The Compose default now creates a separate `pgdata19` volume. An existing `pgdata` volume stays
on disk. Starting the new service without a restore will show an empty workspace. Do not mount a 16
data directory in the 19 container or remove the old volume.

1. Stop writes and use the previous Compose definition to dump the old database with `pg_dump -Fc`.
   Back up roles separately. Keep both backups private and verify a restore before switching.
2. In a separate PostgreSQL 19 instance with pgvector installed, create an empty database and restore
   with `pg_restore --exit-on-error`. The Compose bootstrap already creates tables in `forge_hub`,
   so restore to a different empty database to avoid conflicts. Provision the required owners first.
3. Run the migrations below against the restored database. Check owner isolation, document and vector
   counts, embedding dimensions, and a known search. Point the application at the restored database
   only after verification. Do not mix 768-dimensional and 1,024-dimensional indexes.
4. For rollback before resuming writes, restore the earlier Compose definition and connection settings
   and start the old 16 volume. After writes resume, reconcile new data before any rollback.

## Apply migrations

For local development, set `FORGE_HUB_POSTGRES_PASSWORD` privately before running `docker compose up -d postgres`
from the repository root. The loopback database is `forge_hub`. Compose runs `bootstrap.sql` only when it
initializes an empty data directory. Run the versioned migrator even on a fresh Compose database to
record the expected migrations. Startup migrations default to off and production requires them off.

Before upgrading an existing database, confirm the target, review the migration files and verify a
backup and restore procedure. Set `VECTOR_DB_URL` to the migration connection in your operator
environment. This identity needs the privileges to create or upgrade the application objects and
install the two extensions if they are absent. The connection's search path must select the
application schema first and include the schemas that provide the extensions.

From the repository root, using the backend environment:

```sh
cd apps/backend
python -m app.migrate --apply
```

The migrator applies and records the versions in one transaction. After a failure, fix the cause
before retrying. Reverting a successfully applied data migration requires the reviewed restore plan.

## Model selection and upgrades

Fresh Compose databases and the migrator default to a 1,024-dimensional index for
`EMBEDDING_MODEL=BAAI/bge-m3`. The default ranking model is
`RERANKER_MODEL=Qwen/Qwen3-Reranker-0.6B`. Existing environment variables override these defaults.

For an existing 768-dimensional MPNet database, set the following values for both
the migrator and API before upgrading the code to retain the existing encoder.

```dotenv
EMBEDDING_MODEL=sentence-transformers/all-mpnet-base-v2
RERANKER_MODEL=Qwen/Qwen3-Reranker-0.6B
```

To switch to BGE, keep the old database intact. Point the migrator and API at a
separate empty database, use the BGE settings above and remove any old
`EMBEDDING_DIMENSION` override. Run the migrator, re-upload the original PDFs
and verify retrieval before switching traffic. Existing history stays in the
original database. To roll back, restore the previous connection and model
settings together and restart the API. Startup rejects a mismatched vector width.

For a fresh MPNet installation, run the migrator on an empty database without
the Compose bootstrap. The optional previous scorer is selected explicitly with `RERANKER_MODEL=BAAI/bge-reranker-v2-m3`. Changing only the reranker preserves the index.

The dense evidence threshold defaults to 0.55 for BGE-M3 and 0.35 for MPNet.
Set `SIMILARITY_THRESHOLD` to override it. An explicit chat request `threshold`
takes precedence. The selected reranker scores evidence for refusal checks.
Inference failures return HTTP 503. Look for `ranking_backend` in retrieval
logs to verify the active scorer. Restart after correcting a model load error.
The default `auto` device uses the CPU when available CUDA memory is low.
Pin `EMBEDDING_DEVICE` and `RERANKER_DEVICE` independently to `cpu` or `cuda`
when benchmarking. Verify quality and memory use on the target hardware.

## Provision and verify the runtime login

For production, use an operator authorized to manage roles and grant privileges on the migrated
schema. With `OPERATOR_DSN` set privately, run from the repository root:

```sh
psql "$OPERATOR_DSN" -X -v ON_ERROR_STOP=1 -f scripts/runtime_role.sql
```

The script provisions the `forge_hub_runtime` permission role. As the operator, grant that role to
a dedicated non-owner login that inherits its privileges. The login needs its own credential,
access to the database, and the same application schema search path. Keep it out of owner and
privileged roles. Configure the backend with this login's connection and `RUN_MIGRATIONS=false`.

Set `RUNTIME_DSN` privately to the connection the backend will use. For local development it can
reference the local Compose login.

```sh
psql "$RUNTIME_DSN" -X -v ON_ERROR_STOP=1 -f scripts/validate_db.sql
```

The read-only check requires both extensions, all application tables in the active schema, and the
expected migration records. After starting the backend, use `/ready` to confirm runtime permission
checks in production, PostgreSQL connectivity and model readiness.
