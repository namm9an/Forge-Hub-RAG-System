from types import SimpleNamespace

import numpy as np
import pytest
from app import embeddings
from app.config import Settings

ENCODER = "BAAI/bge-m3"


def test_model_dimension_is_bound_to_encoder():
    defaults = Settings()
    assert defaults.embedding_model == ENCODER
    assert defaults.reranker_model == "Qwen/Qwen3-Reranker-0.6B"
    assert defaults.embedding_dimension == 1024
    mpnet = "sentence-transformers/all-mpnet-base-v2"
    assert Settings(embedding_model=mpnet).embedding_dimension == 768
    for model, size in [(ENCODER, 768), (mpnet, 1024)]:
        with pytest.raises(ValueError, match="dimension"):
            Settings(embedding_model=model, embedding_dimension=size)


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
