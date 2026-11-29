"""Offline regressions for full parent reranking and set-based deduplication."""

import pytest

from app import chat, retrieval
from app.config import Settings


@pytest.mark.asyncio
async def test_boundary_shingle_similarity_collapses_and_refills_ranked_parents(monkeypatch):
    async def memory_backend():
        return None

    async def no_sql(*args, **kwargs):
        pytest.fail("Cosine deduplication must not use placeholder memory embeddings")

    monkeypatch.setattr(retrieval, "get_pool", memory_backend)
    monkeypatch.setattr(retrieval, "fetch", no_sql)

    first = "one two three four five six seven eight nine ten eleven twelve thirteen"
    # Eight shared shingles out of ten in the union sits exactly at the threshold.
    rows = [
        {"chunk_id": "first", "content": first},
        {"chunk_id": "copy", "content": first.replace("thirteen", "thirty")},
        {"chunk_id": "next", "content": "Reuse the recorded settlement date for invoice reconciliation."},
        {"chunk_id": "third", "content": "Confirm lookup latency by inspecting the application metrics."},
    ]

    class Ranker:
        def rerank(self, query, candidates, top_k=None):
            assert top_k is None
            return list(candidates)

    selected = await chat._rank_parent_candidates(
        Ranker(), Settings(), query="audit", candidates=rows, top_k=3,
        session_id="test-session", user_id="test-user",
    )
    assert [item["chunk_id"] for item in selected] == ["first", "next", "third"]
