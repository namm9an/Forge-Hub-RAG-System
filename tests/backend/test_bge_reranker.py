from types import SimpleNamespace

import numpy as np
import pytest
from app import gating
from app.config import Settings

RERANKER = "BAAI/bge-reranker-v2-m3"


def test_default_gate_rejects_incidental_bge_matches_and_respects_overrides():
    from app.schemas import ChatRequest

    request = ChatRequest(query="Which archive retains logs?", session_id="test")
    passage = {"content": "The archive contains files.", "dense_score": 0.51,
               "sparse_score": 0.1, "rerank_score": 0.0}
    gate = gating.EvidenceEvaluator(Settings().similarity_threshold)
    assert gate.evaluate(request.query, [passage], request.threshold)[1]
    assert not gate.evaluate(request.query, [passage], 0.35)[1]
    assert Settings(embedding_model="sentence-transformers/all-mpnet-base-v2").similarity_threshold == 0.35
    assert Settings(similarity_threshold=0.6).similarity_threshold == 0.6


def test_bge_orders_by_expanded_query_but_checks_original_support(monkeypatch):
    ranker = gating.get_reranker(RERANKER, 512, "cpu")
    assert ranker is gating.get_reranker(RERANKER, 512, "cpu")
    inputs = [{"content": "a"}, {"content": "b"}]
    query = "What is repeated multiplication?"
    monkeypatch.setattr(ranker, "_scores", lambda q, texts: [1., -2.] if q == query else [-5., 8.])
    output = ranker.rerank(query, inputs, top_k=1)
    assert output[0]["content"] == "b"
    assert output[0]["rerank_score"] == pytest.approx(1 / (1 + np.exp(2)))
    assert "rerank_score" not in inputs[1]
    assert ranker.backend == "bge"
    with pytest.raises(ValueError):
        gating.get_reranker("ms-marco-TinyBERT-L-2-v2")


def test_bge_reports_failure_then_recovers(monkeypatch):
    ranker = gating.get_reranker(RERANKER)
    monkeypatch.setattr(ranker, "_scores", lambda *args: [float("nan")])
    with pytest.raises(gating.NeuralRerankUnavailable):
        ranker.rerank("q", [{"content": "a"}])
    assert ranker.backend == "unavailable"
    monkeypatch.setattr(ranker, "_scores", lambda *args: [1.])
    assert ranker.rerank("q", [{"content": "a"}])[0]["rerank_score"] > 0.5
    assert ranker.backend == "bge"


_real_scores = gating.BGEReranker._scores


def test_bge_scorer_batches_and_pins_weights(monkeypatch):
    import torch
    import transformers
    from app.bge import RANK_REVISION, BGEReranker

    class Batch(dict):
        def to(self, device):
            assert device == "cpu"
            return self

    class Tokenizer:
        def __call__(self, queries, passages, **kwargs):
            assert queries == ["test"] * len(passages)
            assert len(queries) <= 8 and kwargs["max_length"] == 512
            return Batch(tokens=torch.tensor([int(p) for p in passages]))

    class Model(torch.nn.Module):
        device = "cpu"

        def forward(self, tokens):
            assert not self.training and not torch.is_grad_enabled()
            return SimpleNamespace(logits=tokens[:, None])

    def load(name, **kwargs):
        assert name == RERANKER and kwargs["revision"] == RANK_REVISION
        assert kwargs["use_safetensors"] and not kwargs["trust_remote_code"]
        return Model()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    monkeypatch.setattr(transformers.AutoModelForSequenceClassification, "from_pretrained", load)
    ranker = BGEReranker(512, "cpu")
    assert _real_scores(ranker, "test", [str(i) for i in range(11)]) == list(range(11))
