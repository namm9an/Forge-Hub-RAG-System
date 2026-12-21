"""Qwen reranker configuration, tokenization and relevance scores."""
from types import SimpleNamespace

import pytest
from app import gating
from app.config import Settings

_real_scores = gating.QwenReranker._scores
MODEL = "Qwen/Qwen3-Reranker-0.6B"


def test_selected_pair_and_cache_identity():
    settings = Settings()
    assert (settings.embedding_model, settings.reranker_model) == ("BAAI/bge-m3", MODEL)
    ranker = gating.get_reranker()
    assert ranker.model_name == MODEL
    assert gating.get_reranker("BAAI/bge-reranker-v2-m3") is not ranker
    assert gating.get_reranker().model_name == MODEL
    with pytest.raises(ValueError):
        gating.get_reranker("unknown")


def test_yes_minus_no_and_suffix(monkeypatch):
    import torch
    import transformers
    from app.qwen import QwenReranker
    calls = []
    class Inputs(dict):
        def to(self, device):
            return self

    class Tokens:
        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            if text.startswith("<|im_end|>"):
                return [7, 8]
            if text == "\n<Document>: ":
                return [3]
            if text.endswith("<Document>: "):
                return [1] * (580 if "long" in text else 80)
            if text.endswith("<Query>: "):
                return [1] * 55
            if text == "doc":
                return [9] * 600
            if text.startswith("long"):
                return [1] * 600
            assert "<Query>: test" in text and "<Document>:" in text
            return [1] * 600

        def convert_tokens_to_ids(self, value):
            return {"yes": 2, "no": 0}[value]

        def pad(self, batch, **kwargs):
            assert all(len(ids) == 512 and ids[-2:] == [7, 8] for ids in batch["input_ids"])
            if len(calls) >= 2:
                assert batch["input_ids"][0][-35:] == [3] + [9] * 32 + [7, 8]
            return Inputs(n=len(batch["input_ids"]))

    class Model(torch.nn.Module):
        device = "cpu"
        def forward(self, n, use_cache, logits_to_keep):
            assert not self.training and not torch.is_grad_enabled()
            assert not use_cache and logits_to_keep == 1
            calls.append(n)
            return SimpleNamespace(logits=torch.tensor([[[5., 99., 3.]]]).repeat(n, 1, 1))

    def load(name, **kwargs):
        assert name == MODEL and kwargs["revision"] == "e61197ed45024b0ed8a2d74b80b4d909f1255473"
        assert not kwargs["trust_remote_code"]
        if "padding_side" in kwargs:
            assert kwargs["padding_side"] == "left"
            return Tokens()
        assert kwargs["use_safetensors"]
        return Model()

    for cls in (transformers.AutoTokenizer, transformers.AutoModelForCausalLM):
        monkeypatch.setattr(cls, "from_pretrained", load)
    ranker = QwenReranker(512, "cpu")
    assert _real_scores(ranker, "test", ["doc"] * 9) == [-2.] * 9
    assert max(calls) <= 8
    assert _real_scores(ranker, "long" * 600, ["doc"]) == [-2.]
