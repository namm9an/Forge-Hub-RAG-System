"""Qwen3 causal reranking with the frozen 0.6B experiment prompt."""
from .bge import BGEReranker, select_device
from .config import QWEN_RERANKER

REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
          'and the Instruct provided. Note that the answer can only be "yes" or "no".'
          '<|im_end|>\n<|im_start|>user\n'
          '<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: ')
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class QwenReranker(BGEReranker):
    model_name = QWEN_RERANKER
    backend_name = "qwen3"

    def _scores(self, query, texts):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self._model is None:
            device = select_device(self.device, 3)
            options = dict(revision=REVISION, trust_remote_code=False)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, padding_side="left", **options)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name, **options, use_safetensors=True, weights_only=True,
                dtype=torch.float16 if device == "cuda" else torch.float32,
            ).eval().to(device)

        tok = self._tokenizer
        yes, no = (tok.convert_tokens_to_ids(word) for word in ("yes", "no"))
        suffix = tok.encode(SUFFIX, add_special_tokens=False)
        # Long questions must leave room for the passage and the decision suffix.
        header = f"{PREFIX}{query}\n<Document>: "
        budget = self.max_length - len(suffix)
        short_header = None
        if len(tok.encode(header, add_special_tokens=False)) > budget - 32:
            prefix = tok.encode(PREFIX, add_special_tokens=False)
            delimiter = tok.encode("\n<Document>: ", add_special_tokens=False)
            available = budget - len(prefix) - len(delimiter) - 32
            if available < 1:
                raise ValueError("Insufficient Qwen reranker context")
            query_ids = tok.encode(query, add_special_tokens=False)[:available]
            short_header = prefix + query_ids + delimiter
        scores = []
        with torch.inference_mode():
            for start in range(0, len(texts), 8):
                batch = []
                for text in texts[start:start + 8]:
                    if short_header is None:
                        ids = tok.encode(header + text, add_special_tokens=False)
                    else:
                        ids = short_header + tok.encode(text, add_special_tokens=False)
                    batch.append(ids[:budget] + suffix)
                inputs = tok.pad({"input_ids": batch}, padding=True, return_tensors="pt").to(self._model.device)
                logits = self._model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float()
                scores.extend((logits[:, yes] - logits[:, no]).tolist())
        return scores
