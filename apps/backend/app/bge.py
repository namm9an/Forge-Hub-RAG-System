"""Order passages with expanded terms and score support with the original query."""
import math
import os
import re
import threading

from loguru import logger

from .config import BGE_RERANKER

RANK_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"


# Search synonyms only. Never add them to user prompts, sparse operators or evidence checks.
_TERMS = (
    (r"(?:largest|biggest|highest) (?:down )?to (?:smallest|tiniest|lowest)", "sort descending reverse order"),
    (r"(?:smallest|lowest) (?:up )?to (?:largest|highest)", "sort ascending order"),
    (r"(?:ignore|ignoring|disregard|without regard to) (?:case|capitali[sz]ation)", "case insensitive"),
    (r"collation", "sorting"),
    (r"octets?", "bytes"),
    (r"(?:rotational leverage|moment of (?:a )?force)", "torque newton metre"),
    (r"(?:literal(?:ly)?[^?]{0,30}backslashes|backslashes[^?]{0,30}literal(?:ly)?)", "raw string escape sequences"),
    (r"(?:unicode|glyph|character)[ -](?:number|identifier|value)", "Unicode code point ord"),
    (r"(?:silently (?:discard|skip|disappear)|skip invalid)\b(?=.*\b(?:decoding|transcoding|bytes)\b)", "decode errors ignore"),
    (r"(?:number|numeral)\b[^?]{0,48}\bglyph", "Unicode code point ord"),
    (r"(?:tied (?:entries|items)|relative order of equal)", "stable sort equal keys"),
    (r"(?:names|variables|unpack)\b[^?]{0,60}\bfixed-length (?:record|sequence)", "sequence unpacking tuple assignment"),
    (r"(?:index|ordinal)(?:-and-| and )element pairs", "enumerate iteration index value"),
    (r"(?:rethrowing|re-raising)\b", "exception chaining raise from"),
    (r"(?:broken|invalid|damaged) (?:bytes|octets)", "Unicode decoding errors"),
    (r"transcoding", "encoding decoding"),
    (r"repeated multiplication", "exponentiation power"),
    (r"round(?:ing)? (?:\w+ ){0,2}down", "floor"),
    (r"whole (?:numbers|quantities)", "integers"),
    (r"(?:cached|saved) repl(?:y|ies)", "cached response"),
)


LOW_VARIATION = re.compile(
    r"\b(?:(?:fluctuat(?:e[sd]?|ing)|var(?:y|ies|ied)) less|less (?:noisy|variable)|"
    r"lower (?:variance|variability)|more stable)\b", re.I,
)
MEASUREMENT = re.compile(r"\b(?:measures?|measurements?|metrics?|scores?|error|loss|accuracy)\b", re.I)


def model_range_subject(question: str) -> str | None:
    """An explicit size comparison within a model family, with its name if supplied."""
    if not re.search(r"\b(?:how (?:big|large)|size[s]?|parameter[s]?)\b", question, re.I):
        return None
    if not re.search(r"\b(?:smallest and largest|largest and smallest)\b", question, re.I):
        return None
    family = re.search(r"\b([A-Z][\w.-]*) (?:model )?family\b", question)
    if family:
        return family[1]
    return "" if re.search(r"\b(?:language models?|LLMs?|parameters?)\b", question, re.I) else None


def expand_terms(query: str) -> str:
    if re.search(r'"|\bor\b|(?<!\w)-\S', query, re.I):
        return query
    current = query.partition("\nPrevious user questions:")[0]
    terms = [term for pattern, term in _TERMS if re.search(rf"\b{pattern}\b", current, re.I)]
    if (re.search(r"\b(?:groups?|categories|bins?)\b", current, re.I)
            and re.search(r"\b(?:hardest|easiest|toughest|difficulty)\b", current, re.I)
            and re.search(r"\b(?:questions?|problems?|tasks?|exercises?)\b", current, re.I)):
        terms.append("problems split into difficulty buckets")
    if (re.search(r"\b(?:fall|falls|fell) short of (?:the )?(?:forecast|prediction)s?\b", current, re.I)
            and re.search(r"\b(?:problem|task|exercise)s?\b", current, re.I)
            and re.search(r"\b(?:level|difficulty)\b", current, re.I)):
        terms.append("problem difficulty buckets underperforming predictions")
    if LOW_VARIATION.search(current) and MEASUREMENT.search(current):
        terms.append("metric less noisy")
    if model_range_subject(current) is not None:
        terms.append("model size parameter range")
    # Keep terms next to the current question so long follow-up history cannot truncate them.
    expanded = " ".join([current, *terms]) + query[len(current):]
    return expanded if len(expanded) <= 4000 else query


def select_device(preference, min_gib):
    import torch

    # Concurrent tensor reads can exhaust Windows I/O resources (error 1450).
    if os.name == "nt":
        os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    if preference == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        if preference == "cuda" or torch.cuda.mem_get_info()[0] >= min_gib * 2**30:
            return "cuda"
    if preference == "cuda":
        raise RuntimeError("CUDA was requested but is unavailable")
    return "cpu"


class NeuralRerankUnavailable(RuntimeError):
    pass


class BGEReranker:
    model_name = BGE_RERANKER
    backend_name = "bge"

    def __init__(self, max_length=512, device="auto"):
        self.max_length = max_length
        self.device = device
        self._model = None
        self._lock = threading.Lock()
        self.backend = "unavailable"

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

    def rerank(self, query, candidates, top_k=None):
        if not candidates:
            return []
        texts = [c["content"] if isinstance(c, dict) else c.content for c in candidates]
        expanded = expand_terms(query)
        with self._lock:
            try:
                support = self._scores(query, texts)
                ranking = support if query == expanded else self._scores(expanded, texts)
                for scores in (support, ranking):
                    if len(scores) != len(texts) or not all(map(math.isfinite, scores)):
                        raise ValueError("Invalid reranker scores")
            except Exception as exc:
                self.backend = "unavailable"
                logger.warning("{} inference failed ({})", self.model_name, type(exc).__name__)
                raise NeuralRerankUnavailable("Neural reranker is unavailable") from exc
            self.backend = self.backend_name

        ordered = sorted(range(len(texts)), key=ranking.__getitem__, reverse=True)
        result = []
        for index in ordered[:top_k]:
            # The bounded score preserves the API range. It is not a probability of truth.
            score = 0.5 + 0.5 * math.tanh(support[index] / 2)
            item = candidates[index]
            if isinstance(item, dict):
                result.append(dict(item, rerank_score=score))
            else:
                result.append(item.model_copy(update={"rerank_score": score}))
        return result
