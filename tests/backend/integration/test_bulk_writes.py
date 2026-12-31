"""Exercise the batch boundary using real transaction and vector storage."""
import asyncio

import httpx
import pytest


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_upload_and_backfill_preserve_chunk_vector_pairs(authenticated_database, monkeypatch):
    from app import app, documents, embeddings

    credentials, connection = authenticated_database
    count = 17
    records = [
        dict(chunk_index=i, content=f"Line {i}", heading="Notes", content_hash=f"h{i}",
             token_count=2, page_number=i+1, page_numbers=[i+1, count+1] if i % 2 else [i+1])
        for i in range(count)
    ]
    monkeypatch.setattr(documents, "_prepare_pdf", lambda *args: {
        "filename": "notes.pdf", "file_size": 5, "total_pages": count+1, "chunks": records,
    })

    async def encode(model, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * 1024
            vector[int(text.split()[-1])] = 1.0
            vectors.append(vector)
        return vectors

    monkeypatch.setattr(documents, "_embed_texts", encode)
    monkeypatch.setattr(embeddings, "_embed_texts", encode)
    fetch = documents.fetch

    async def reorder_insert_results(statement, *args):
        rows = await fetch(statement, *args)
        return rows[::-1] if "INSERT INTO chunks" in statement else rows

    monkeypatch.setattr(documents, "fetch", reorder_insert_results)

    async def check_pairs():
        rows = await connection.fetch(
            "SELECT chunk_index, heading, page_numbers, (embedding::real[])[chunk_index+1] AS match "
            "FROM chunks c JOIN embeddings e ON e.chunk_id = c.id ORDER BY chunk_index"
        )
        assert [tuple(row) for row in rows] == [
            (i, "Notes", r["page_numbers"], 1.0) for i, r in enumerate(records)
        ]

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test",
        headers=credentials("writer"), params={"session_id": "bulk-write"},
    ) as client:
        queries = []
        with connection.query_logger(queries.append):
            result = await client.post("/api/documents/upload", files={"files": ("notes.pdf", b"%PDF-", "application/pdf")})
        assert result.status_code == 200, result.text
        await asyncio.sleep(0)
        upload = [q.query for q in queries if "INSERT INTO chunks" in q.query or "INSERT INTO embeddings" in q.query]
        await check_pairs()

        await connection.execute("DELETE FROM embeddings")
        queries.clear()
        with connection.query_logger(queries.append):
            result = await client.post("/api/embeddings/generate")
        assert result.status_code == 200 and result.json()["generated"] == count
        await asyncio.sleep(0)
        backfill = [q.query for q in queries if "INSERT INTO embeddings" in q.query]
        await check_pairs()
        assert (await client.post("/api/embeddings/generate")).json()["generated"] == 0
        assert 0 < len(upload) <= 4
        assert 0 < len(backfill) <= 2
