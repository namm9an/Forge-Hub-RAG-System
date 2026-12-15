import numpy as np
import pytest
from types import SimpleNamespace

from app import embeddings, gating
from app.config import Settings


ENCODER = "BAAI/bge-m3"
RERANKER = "BAAI/bge-reranker-v2-m3"


def test_model_dimension_is_bound_to_encoder():
    defaults = Settings()
    assert defaults.embedding_model == ENCODER
    assert defaults.reranker_model == RERANKER
    assert defaults.embedding_dimension == 1024
    mpnet = "sentence-transformers/all-mpnet-base-v2"
    assert Settings(embedding_model=mpnet).embedding_dimension == 768
    for model, size in [(ENCODER, 768), (mpnet, 1024)]:
        with pytest.raises(ValueError, match="dimension"):
            Settings(embedding_model=model, embedding_dimension=size)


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


def test_bge_encoding_and_serialization(monkeypatch):
    calls = []
    model = SimpleNamespace(
        get_embedding_dimension=lambda: 1024,
        encode=lambda texts, **kwargs: np.eye(len(texts), 1024),
    )
    monkeypatch.setattr(embeddings, "_model", None)
    monkeypatch.setattr(embeddings, "SentenceTransformer", lambda name, **opts: calls.append(opts) or model)
    cfg = Settings(embedding_model=ENCODER, embedding_device="cpu")
    assert embeddings.get_model(cfg) is model
    assert calls[0]["device"] == "cpu" and len(calls[0]["revision"]) == 40
    assert model.max_seq_length == 384
    vector, = embeddings._encode_texts(model, ["example"])
    assert embeddings._as_pgvector(vector, cfg.embedding_dimension).count(",") == 1023
    with pytest.raises(ValueError):
        embeddings._as_pgvector(vector, 768)


def test_bge_reorders_without_overwriting_gate_scores(monkeypatch):
    ranker = gating.get_reranker(RERANKER, 512, "cpu")
    assert ranker is gating.get_reranker(RERANKER, 512, "cpu")
    inputs = [{"content": "a", "rerank_score": .9}, {"content": "b", "rerank_score": .2}]
    ranker.gate_reranker.backend = "flashrank"
    monkeypatch.setattr(ranker.gate_reranker, "rerank", lambda *a, **kw: list(inputs))
    monkeypatch.setattr(ranker, "_scores", lambda query, texts: [-5., 8.])
    assert ranker.rerank("q", inputs, top_k=1) == inputs[1:]
    assert ranker.backend == "bge"
    monkeypatch.setattr(ranker, "_scores", lambda query, texts: [float("nan"), 0.])
    assert ranker.rerank("q", inputs, require_neural=True) == inputs
    assert ranker.backend == "flashrank"
    assert gating.get_reranker("ms-marco-TinyBERT-L-2-v2") is not ranker


def test_bge_requires_neural_gate_in_production():
    ranker = gating.get_reranker(RERANKER)
    with pytest.raises(gating.NeuralRerankUnavailable):
        ranker.rerank("q", [{"content": "a"}], require_neural=True)


def test_device_auto_avoids_overcommitting_small_gpu(monkeypatch):
    import torch
    from app.bge import select_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (300 * 2**20, 2**31))
    assert select_device("auto", 2) == "cpu"
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (6 * 2**30, 8 * 2**30))
    assert select_device("auto", 3) == "cuda"
    assert select_device("cpu", 2) == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_device("auto", 2) == "cpu"
    with pytest.raises(RuntimeError, match="CUDA"):
        select_device("cuda", 2)


def test_bge_scorer_batches_and_pins_weights(monkeypatch):
    import torch
    import transformers
    from app.bge import BGEReranker, RANK_REVISION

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
    ranker = BGEReranker(SimpleNamespace(max_length=512), "cpu")
    assert ranker._scores("test", [str(i) for i in range(11)]) == list(range(11))
