"""An out-of-pool bridge under real PostgreSQL owner and session isolation."""
import pytest

from app import retrieval
from app.chat import _rank_parent_candidates
from app.config import Settings

pytestmark = [pytest.mark.postgres, pytest.mark.asyncio]


def vector(x, i):
    values = [x] + [0] * 1023
    if i:
        values[i] = 100
    return "[" + ",".join(map(str, values)) + "]"


async def seed(conn, sid, owner, count):
    await conn.execute("INSERT INTO sessions(session_id,user_id) VALUES($1,$2)", sid, owner)
    doc = await conn.fetchval(
        "INSERT INTO documents(session_id,filename,file_size) VALUES($1,'test.pdf',1) RETURNING id", sid)
    for i in range(count):
        title = "Saffron Guide" if i == count - 1 else f"Volume {i}"
        body = "See Saffron Guide for the recovery procedure" if i == 0 else f"Independent topic {i}"
        cid = await conn.fetchval(
            """INSERT INTO chunks(document_id,chunk_index,content,content_hash,heading)
               VALUES($1,$2,$3,$4,$5) RETURNING id""", doc, i, body, str(i), title)
        await conn.execute("INSERT INTO embeddings(chunk_id,embedding) VALUES($1,$2::vector)",
                           cid, vector(100 - i, i))
    return str(doc), str(cid)


async def test_adaptive_owner_and_joint(postgres_connection, monkeypatch):
    conn = postgres_connection
    doc, target = await seed(conn, "a", "alice", 9)
    await seed(conn, "b", "bob", 3)
    await seed(conn, "c", "alice", 3)
    calls = []

    async def pool():
        return conn

    async def fetch(sql, *args):
        calls.append(sql)
        return await conn.fetch(sql, *args)

    monkeypatch.setattr(retrieval, "get_pool", pool)
    monkeypatch.setattr(retrieval, "fetch", fetch)
    v = vector(1, 0)
    rows = await retrieval._dense_search(v, "a", 7, user_id="alice")
    base = retrieval.compute_rrf_fusion(rows, [], top_k=7)
    assert target not in [r.chunk_id for r in base]
    calls.clear()
    result = await retrieval._expand_owned("recovery", v, base, "a", "alice", 7)
    assert len(calls) == 2
    assert len(result) == len({r.chunk_id for r in result}) == 7
    assert {r.document_id for r in result} == {doc}
    assert target in result[0]._linked_ids
    assert "_linked_ids" not in result[0].model_dump()

    class FixtureRanker:
        def rerank(self, query, candidates):
            return sorted(candidates, key=lambda x: x.chunk_id == target)

    ranked = await _rank_parent_candidates(FixtureRanker(), Settings(), query="recovery",
                                          candidates=result, top_k=5, session_id="a", user_id="alice")
    assert ranked[4].chunk_id == target
    assert all(r.document_id == doc for r in ranked)
    calls.clear()
    await retrieval._expand_owned("recovery", v, result, "a", "alice", 7)
    assert len(calls) == 1
