"""Optional BGE parent ranking with separate FlashRank evidence scores."""
import math
import threading

from loguru import logger

from .config import BGE_RERANKER

RANK_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"


def select_device(preference, min_gib):
    import torch

    if preference == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        if preference == "cuda" or torch.cuda.mem_get_info()[0] >= min_gib * 2**30:
            return "cuda"
    if preference == "cuda":
        raise RuntimeError("CUDA was requested but is unavailable")
    return "cpu"


class BGEReranker:
    model_name = BGE_RERANKER

    def __init__(self, gate_reranker, device):
        self.gate_reranker = gate_reranker
        self.max_length = gate_reranker.max_length
        self.device = device
        self._model = None
        self._disabled = False
        self._lock = threading.Lock()

    @property
    def backend(self):
        gate = self.gate_reranker.backend
        return "bge" if gate == "flashrank" and not self._disabled else gate

    def _scores(self, query, texts):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self._model is None:
            device = select_device(self.device, 2)
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, revision=RANK_REVISION, trust_remote_code=False
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, revision=RANK_REVISION, trust_remote_code=False,
                use_safetensors=True, weights_only=True,
                dtype=torch.float16 if device == "cuda" else torch.float32,
            ).eval().to(device)

        scores = []
        with torch.inference_mode():
            for start in range(0, len(texts), 8):
                batch = texts[start:start + 8]
                inputs = self._tokenizer(
                    [query] * len(batch), batch, padding=True, truncation=True,
                    max_length=self.max_length, return_tensors="pt",
                ).to(self._model.device)
                scores.extend(self._model(**inputs).logits.float().flatten().tolist())
        return scores

    def rerank(self, query, candidates, top_k=None, *, require_neural=False):
        # Keep refusal decisions on their existing scale. BGE logits only determine order.
        ranked = self.gate_reranker.rerank(query, candidates, require_neural=require_neural)
        if not ranked or self.gate_reranker.backend != "flashrank":
            return ranked[:top_k]
        with self._lock:
            if not self._disabled:
                try:
                    scores = self._scores(query, [c["content"] if isinstance(c, dict) else c.content for c in ranked])
                    if len(scores) != len(ranked) or not all(map(math.isfinite, scores)):
                        raise ValueError("Invalid BGE scores")
                    ranked = [ranked[i] for i in sorted(range(len(ranked)), key=scores.__getitem__, reverse=True)]
                except Exception as exc:
                    # Avoid retrying a large model download or OOM on every request.
                    self._disabled = True
                    self._model = None
                    logger.warning("BGE ranking unavailable ({}), using FlashRank until restart", type(exc).__name__)
        return ranked[:top_k]
