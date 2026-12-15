"""Exercise the upload transaction across a real process interruption."""

import asyncio
from contextlib import asynccontextmanager
from multiprocessing import get_context
import sys
from types import ModuleType
import uuid

import httpx
import pytest

from conftest import ContractEncoder, _postgres_port, _real_create_pool, _test_database_url


SESSION = "ingestion-crash-check"
OWNER = "ingestion-owner"
QUERY = "orchard inventory"


async def _upload(client, filename):
    from tests.rag_eval.benchmark_rag import generate_benchmark_pdf

    content = generate_benchmark_pdf([f"The {filename.removesuffix('.pdf')} orchard inventory lists twelve trees."])
    return await client.post(
        "/api/documents/upload", params={"session_id": SESSION},
        files={"files": (filename, content, "application/pdf")},
    )


def _upload_until_interrupted(search_path, written):
    from pydantic_settings import BaseSettings
    from pydantic_settings.sources import DotEnvSettingsSource

    BaseSettings.settings_customise_sources = classmethod(lambda cls, settings_cls, init_settings, **sources: (init_settings,))
    DotEnvSettingsSource._read_env_files = lambda self: {}
    # This worker uses a fixed encoder so importing Torch would only delay the crash fixture.
    encoder_module = ModuleType("sentence_transformers")
    encoder_module.SentenceTransformer = ContractEncoder
    sys.modules["sentence_transformers"] = encoder_module

    from app import app, db, documents, embeddings
    from app.auth import Principal, require_user

    async def run():
        dsn, _ = _test_database_url()
        app.dependency_overrides[require_user] = lambda: Principal(user_id=OWNER)
        embeddings._model = ContractEncoder()
        async with _real_create_pool(
            dsn, min_size=1, max_size=2, timeout=10, server_settings={"search_path": search_path},
        ) as pool:
            db._pool = pool
            execute = documents.execute

            async def pause_after_write(statement, *args):
                result = await execute(statement, *args)
                if statement.startswith("INSERT INTO embeddings"):
                    written.send(True)
                    await asyncio.Event().wait()
                return result

            documents.execute = pause_after_write
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await _upload(client, "interrupted.pdf")
                raise AssertionError(f"Upload unexpectedly finished with HTTP {response.status_code}")

    asyncio.run(run())


@asynccontextmanager
async def _committed_schema():
    from app.db import SCHEMA_SQL

    dsn, port = _test_database_url()
    token = _postgres_port.set(port)
    schema = "forge_hub_test_" + uuid.uuid4().hex
    try:
        async with _real_create_pool(dsn, min_size=1, max_size=1, timeout=10) as admin:
            await admin.execute(f'CREATE SCHEMA "{schema}"')
            try:
                for extension in ("pgcrypto", "vector"):
                    await admin.execute(f'CREATE EXTENSION IF NOT EXISTS "{extension}" WITH SCHEMA "{schema}"')
                extension_schemas = await admin.fetch(
                    "SELECT n.nspname FROM pg_extension e JOIN pg_namespace n ON n.oid = e.extnamespace "
                    "WHERE e.extname IN ('pgcrypto', 'vector')"
                )
                names = dict.fromkeys([schema, *(row["nspname"] for row in extension_schemas), "public"])
                search_path = ", ".join('"' + name.replace('"', '""') + '"' for name in names)
                async with _real_create_pool(
                    dsn, min_size=1, max_size=3, timeout=10, server_settings={"search_path": search_path},
                ) as pool:
                    await pool.execute(SCHEMA_SQL)
                    yield pool, search_path
            finally:
                await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
    finally:
        _postgres_port.reset(token)


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_killed_upload_never_exposes_partial_document(monkeypatch):
    from app import app, db
    from app.auth import Principal, require_user
    from app.retrieval import _dense_search, _sparse_search

    async with (
        _committed_schema() as (pool, search_path),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        monkeypatch.setattr(db, "_pool", pool)
        app.dependency_overrides[require_user] = lambda: Principal(user_id=OWNER)
        baseline = await _upload(client, "committed.pdf")
        assert baseline.status_code == 200, baseline.text

        context = get_context("spawn")
        read, write = context.Pipe(duplex=False)
        process = context.Process(target=_upload_until_interrupted, args=(search_path, write))
        with read, write:
            process.start()
            try:
                write.close()
                assert await asyncio.to_thread(read.poll, 30), "Upload did not reach the uncommitted embedding write"
                assert read.recv() is True
                vector = "[1," + ",".join(["0"] * 1023) + "]"
                dense = await _dense_search(vector, SESSION, 5, user_id=OWNER)
                sparse = await _sparse_search(QUERY, SESSION, 5, user_id=OWNER)
                assert [row["filename"] for row in dense] == ["committed.pdf"]
                assert [row["filename"] for row in sparse] == ["committed.pdf"]
            finally:
                if process.is_alive():
                    process.kill()
                await asyncio.to_thread(process.join, 10)
                assert process.exitcode not in {None, 0}
                process.close()

        search = await asyncio.wait_for(client.get(
            "/api/search/hybrid", params={"q": QUERY, "session_id": SESSION},
        ), timeout=10)
        assert search.status_code == 200, search.text
        assert [row["filename"] for row in search.json()["results"]] == ["committed.pdf"]
        for table in ("documents", "chunks", "embeddings"):
            assert await pool.fetchval(f"SELECT COUNT(*) FROM {table}") == 1
        assert await pool.fetchval("SELECT total_documents FROM sessions WHERE session_id=$1", SESSION) == 1
