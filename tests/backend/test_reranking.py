import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from app import gating
from app.bge import NeuralRerankUnavailable
from app.gating import get_reranker
from app.schemas import SearchResultItem


def test_reranker_orders_search_results_by_relevance():
    reranker = get_reranker()

    c1 = SearchResultItem(
        chunk_id="chunk_1",
        document_id="doc_1",
        filename="db.pdf",
        page_number=1,
        score=0.03,
        dense_score=0.45,
        sparse_score=0.20,
        content="General database indexing techniques include B-trees and hash indexes.",
    )
    c2 = SearchResultItem(
        chunk_id="chunk_2",
        document_id="doc_1",
        filename="db.pdf",
        page_number=2,
        score=0.02,
        dense_score=0.85,
        sparse_score=0.70,
        content="Write-ahead logging (WAL) guarantees transaction durability by recording modifications before disk writes.",
    )

    query = "How does write-ahead logging provide durability?"
    reranked = reranker.rerank(query=query, candidates=[c1, c2])

    assert len(reranked) == 2
    # c2 is far more relevant to WAL durability than c1, should be ranked #1
    assert reranked[0].chunk_id == "chunk_2"
    assert reranked[0].rerank_score is not None
    assert reranked[1].rerank_score is not None
    assert reranked[0].rerank_score > reranked[1].rerank_score


def test_reranker_accepts_dictionary_candidates():
    reranker = get_reranker()

    dict_candidates = [
        {
            "chunk_id": "dict_1",
            "content": "Supervised fine-tuning of neural language models.",
            "dense_score": 0.40,
            "sparse_score": 0.10,
            "score": 0.015,
        },
        {
            "chunk_id": "dict_2",
            "content": "PostgreSQL Write-Ahead Logging WAL enforces durability in transaction rollback and recovery.",
            "dense_score": 0.88,
            "sparse_score": 0.65,
            "score": 0.018,
        },
    ]

    res = reranker.rerank(query="WAL durability recovery", candidates=dict_candidates)
    assert len(res) == 2
    assert res[0]["chunk_id"] == "dict_2"
    assert res[0]["rerank_score"] > res[1]["rerank_score"]


def test_reranker_recovers_from_invalid_scores_and_serializes_concurrent_requests(monkeypatch):
    ranker = gating.get_reranker()
    active = []
    peak = []

    def scores(query, texts):
        active.append(query)
        peak.append(len(active))
        try:
            time.sleep(0.002)
            if query == "fail":
                raise TimeoutError()
            return {"missing": [], "invalid": [float("nan")]}.get(query, [1.0])
        finally:
            active.pop()

    monkeypatch.setattr(ranker, "_scores", scores)
    def call(query):
        return ranker.rerank(query, [{"content": query}])[0]["content"]

    for event in ["ok", "invalid", "ok", "fail", "missing", "ok"]:
        if event == "ok":
            assert call(event) == event
        else:
            with pytest.raises(NeuralRerankUnavailable):
                call(event)
        assert (ranker.backend != "unavailable") == (event == "ok")
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(call, "abcdef")) == list("abcdef")
    assert max(peak) == 1


@pytest.mark.parametrize("model", [None, "BAAI/bge-reranker-v2-m3"], ids=["default", "bge"])
def test_reranker_does_not_initialize_flashrank(monkeypatch, model):
    attempts = []

    def forbidden_ranker(*args, **kwargs):
        attempts.append(True)
        raise AssertionError("Offline contract tests must not initialize FlashRank")

    monkeypatch.setitem(sys.modules, "flashrank", SimpleNamespace(Ranker=forbidden_ranker))
    candidates = [{"content": "Synthetic contract evidence.", "dense_score": 0.8, "sparse_score": 0.2}]
    ranker = get_reranker() if model is None else get_reranker(model)
    result = ranker.rerank("contract evidence", candidates)
    assert result[0]["rerank_score"] is not None
    assert not attempts
