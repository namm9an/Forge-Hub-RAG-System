"""Deterministic checks for the new no-provider evaluation measurements."""

import random
from hashlib import sha256
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter

import financebench_eval
from financebench_eval import page_metrics, page_selection
from fusion_scores_eval import convex_scores, power_estimate


def test_full_pdf_preparation_preserves_pages_and_normalizes_postgres_text(tmp_path, monkeypatch):
    path = tmp_path / "source.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.add_blank_page(width=100, height=100)
    writer.write(path)
    tokenizer = SimpleNamespace(model_max_length=384)
    monkeypatch.setattr(financebench_eval, "get_model",
                        lambda settings: SimpleNamespace(tokenizer=tokenizer, max_seq_length=384))

    def prepare(payload, name, settings, active_tokenizer, tokens):
        assert settings.max_pages_per_document == 2
        return {"chunks": [{"chunk_index": 0, "content_hash": "source-hash",
                            "content": "one\x00two", "page_numbers": [2]}]}

    monkeypatch.setattr(financebench_eval, "_prepare_pdf", prepare)
    settings = SimpleNamespace(chunk_size_tokens=350, max_pages_per_document=1,
                               model_copy=lambda *, update: SimpleNamespace(**update))
    documents, pages, _ = financebench_eval.prepare_documents(
        tmp_path, {path.name: {1}}, {path.name: {"sha256": sha256(path.read_bytes()).hexdigest()}},
        settings, full_documents=True, compact_pages=False,
    )
    chunk = documents[0]["chunks"][0]
    assert chunk["content"] == "one\ufffdtwo"
    assert chunk["content_hash"] == sha256(chunk["content"].encode()).hexdigest()
    assert pages[chunk["id"]] == {(path.name, 2)}


def test_score_fusion_discounts_weak_lexical_matches():
    trace = {"pgvector": [{"chunk_id": "strong", "dense_score": 0.95},
                          {"chunk_id": "mediocre", "dense_score": 0.25}],
             "keyword": [{"chunk_id": "lexical", "sparse_score": 1.0},
                         {"chunk_id": "mediocre", "sparse_score": 0.01}]}
    assert convex_scores(trace, dense_weight=0.6) == ["strong", "lexical", "mediocre"]
    trace["keyword"] = []
    assert convex_scores(trace, dense_weight=0.6)[0] == "strong"


def test_power_uses_paired_differences():
    left = [0, 0.4, 0.5, 0.8]
    right = [0.1, 0.6, 0.5, 1.0]
    result = power_estimate(left, right)
    assert result["paired_sd"] == pytest.approx(0.09574271)
    assert result["mde"] == pytest.approx(0.134115, rel=0.001)
    assert result["needed"]["0.03"] > result["needed"]["0.05"]


def test_finance_bench_keeps_gold_and_neighboring_pages():
    assert page_selection({0, 4}, 5, random.Random(42)) == [0, 1, 2, 3, 4]
    assert page_selection({4, 20}, 30, random.Random(42)) == page_selection({20, 4}, 30, random.Random(42))
    compact = set(page_selection({4, 20}, 30, random.Random(42), compact=True))
    assert {4, 20} < compact and len(compact) == 4
    assert len(compact & {3, 5, 19, 21}) == 1


def test_finance_bench_page_score_does_not_count_duplicates_or_same_page_in_wrong_document():
    gold = {("right.pdf", 4), ("right.pdf", 8)}
    chunk_pages = {"off": {("wrong.pdf", 4)}, "first": {("right.pdf", 4)},
                   "duplicate": {("right.pdf", 4)}, "second": {("right.pdf", 8)}}
    assert page_metrics(["off", "first", "duplicate"], gold, chunk_pages) == {
        "mrr@5": 0.5, "hit@5": 1.0, "evidence_recall@5": 0.5, "all_evidence@5": 0.0,
    }
    assert page_metrics(["off", "first", "duplicate", "second"], gold, chunk_pages)["all_evidence@5"] == 1
