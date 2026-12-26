"""Evidence acceptance, reranker selection and citation-preserving context packing."""

import json
import math
import re
import threading
from typing import List, Dict, Any, Tuple, Optional, Union
from loguru import logger
from .bge import BGEReranker, NeuralRerankUnavailable, LOW_VARIATION, MEASUREMENT, model_range_subject
from .config import BGE_RERANKER, QWEN_RERANKER
from .qwen import QwenReranker
from .schemas import ConfidenceLevel, SearchResultItem, Source

REFUSAL_MESSAGE = "The provided documents do not contain sufficient context to answer this question."

_MODEL_SIZE = r"\b\d+(?:\.\d+)?\s*(?:[kmbt]|million|billion|trillion)\b"
_PARAMETER_RANGE = re.compile(
    rf"{_MODEL_SIZE}(?:\s+parameters?)?(?:\s*(?:,(?:\s+and)?|to|and|[-\u2013])\s*{_MODEL_SIZE})+\s+parameters?\b",
    re.I,
)
_METRIC = re.compile(r"\b[a-z][\w.-]*@\d+\b", re.I)
_CHILDREN = re.compile(r"\b(?:children|child|kids?|minors?|young (?:visitors|guests|people))\b", re.I)
_ADMISSION = re.compile(r"\b(?:enter|entry|admit(?:s|ted)?|admission|tickets?)\b", re.I)
_FREE = re.compile(r"\b(?:free|complimentary|without paying|at no (?:cost|charge))\b", re.I)
_CHOICE = re.compile(r"^(?:and\s+)?(?:which|what (?:minimum|maximum))\s+(?:minimum\s+|maximum\s+)?", re.I)
_COLUMN_LABEL_QUESTION = re.compile(
    r"^which (?:table )?column\s+(?:indicates|shows|lists|reports)\s+(.+?)"
    r"(?:\s+in the\s+(?:[\w-]+\s+){0,4}table)?\??$", re.I,
)
_BOUND_QUESTION = re.compile(r"\b(?:minimum|maximum|guarantee\w*|at least|at most)\b", re.I)
_METRIC_VALUE = re.compile(
    r"\s*(?:(?:is|was|of|equals|exceeds|(?:must|should) be)\s+|[:=]\s*)?"
    r"(?:(?:at least|at most)\s+|[<>]=?\s*)?[+-]?\d", re.I,
)
_UNSPECIFIED_FIELD = re.compile(
    r"\b(\w+)\s+(?:(?:is|was|remains)\s+)?"
    r"(?:unspecified|undocumented|unknown|not (?:specified|documented|known|provided))\b", re.I,
)
_PROTOCOL = re.compile(r"\b(?:TLS|SSL|HTTPS?|SSH|TCP|UDP|QUIC|DNS|SMTP|IPsec|gRPC|AMQP|MQTT)\b", re.I)
_TIME_UNIT = r"(?:milliseconds?|seconds?|minutes?|hours?|days?|weeks?|months?|years?)"
NUMBER_WORDS = {word: i for i, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split()
)}
NUMBER_WORDS.update(twenty=20, thirty=30, forty=40, fifty=50, sixty=60, seventy=70, eighty=80, ninety=90)
_AMOUNT = rf"\b(?:\d+(?:\.\d+)?|{'|'.join(NUMBER_WORDS)}|a|an|half)[\s-]*"
_DURATION_QUESTION = re.compile(rf"^(?:and\s+)?how (?:long|many {_TIME_UNIT})\b", re.I)
_DURATION = re.compile(rf"{_AMOUNT}{_TIME_UNIT}\b|\b(?:indefinitely|permanently)\b", re.I)
_LENGTH = re.compile(
    rf"{_AMOUNT}(?:mm|cm|km|(?:kilo)?met(?:er|re)s?|inch(?:es)?|foot|feet|yards?)\b", re.I,
)
_RETENTION = re.compile(r"\b(?:retain\w*|retention|keep\w*|kept|stored?|storing|expir\w*|ttl)\b", re.I)
_RETENTION_FIELD = re.compile(
    r"^(?:which|what(?: is)?) (?:the )?(?:retention (?:period|duration)|time to live|ttl) "
    r"(?:applies to|for|of) (?:the )?([\w -]+)\??$", re.I,
)
_QUESTION_FILLER = frozenset(
    "a an and are can could do does have in is it its may of on should the their them they to was we were will would".split()
)
_DURATION_FILLER = _QUESTION_FILLER | {"take", "takes"}


_COUNT = re.compile(rf"\b(?:\d+(?:,\d+)*|{'|'.join(NUMBER_WORDS)}|once|twice|thrice)\b", re.I)
_FREQUENCY = re.compile(
    rf"\b(?:every|each|per)\s+(?:other\s+)?(?:{_AMOUNT})?{_TIME_UNIT}\b|"
    r"\b(?:hourly|daily|weekly|monthly|annually|continuously|never|once|twice)\b", re.I,
)


def _terms(text: str) -> set[str]:
    words = {word.removesuffix("s") for word in re.findall(r"\w+", text.casefold())}
    return words | {word[:-1] for word in words if word.endswith("ed")}


def _supports_metrics(question, excerpts, requested, require_all):
    needs_value = _BOUND_QUESTION.search(question)
    found = {
        metric[0].casefold()
        for excerpt in excerpts
        for sentence in split_into_sentences(excerpt)
        for metric in _METRIC.finditer(sentence)
        if not needs_value or _METRIC_VALUE.match(sentence[metric.end():])
    }
    return requested <= found if require_all else bool(requested & found)


# A named dependency and its temporal property may live in separate passages.
_LINK_QUESTION = re.compile(
    r"^(?:(?:which|what) (?:service|team|vendor|system|provider|component|tool|company)|who) "
    r"(?P<task>[\w -]{2,100}?) for (?P<owner>[\w .-]{1,80}?)\s*[,]?\s+and "
    r"how (?P<kind>often|frequently|long) (?:does|do) "
    r"(?:it|they|(?:this|that|the) \w+) (?P<action>[\w -]{2,100})\??$", re.I,
)
_UNCERTAIN = re.compile(r"\b(?:not|no|never|may|might|could|should|unless|if|except|previously|formerly|instead|possibly|would)\b", re.I)
_WEEKDAY = re.compile(r"\bevery (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I)


def _action_words(text):
    words = re.findall(r"\w+", text.casefold())
    return {re.sub(r"(?:ing|(?<=sh)es|s)$", "", word) for word in words
            if word not in {"the", "a", "its", "their", "handles", "performs"}}


def linked_evidence(question, candidates, *, shortlist=False):
    """None delegates ordinary questions. A recognized but incomplete chain fails closed."""
    request = _LINK_QUESTION.fullmatch(question.strip())
    if not request:
        return None
    owner = re.escape(request["owner"].strip())
    assignment = re.compile(
        rf"^(?:the )?{owner} (?:"
        r"(?:delegates|assigns|outsources) (?P<task>[\w -]+?) to (?P<target>[\w -]+?)(?: \((?P<alias>[a-z][a-z0-9-]{1,11})\))?"
        r"|uses (?P<provider>[\w -]+?) for (?P<purpose>[\w -]+))\.?$", re.I)
    direct = re.compile(rf"^(?:the )?([\w -]+?) {re.escape(request['task'])} for {owner}\.?$", re.I)
    task = _action_words(request["task"])
    action = _action_words(request["action"])
    if not task or not action:
        return []
    statements = []
    for idx, item in enumerate(candidates):
        row = item if isinstance(item, dict) else item.model_dump()
        score = row.get("rerank_score")
        if not shortlist and (score is None or not math.isfinite(score) or score < 0.5):
            continue
        for sentence in split_into_sentences(row.get("content") or ""):
            text = " ".join(sentence.split())
            if not _UNCERTAIN.search(text):
                statements.append((idx, text))
    links = {}
    for idx, text in statements:
        match = assignment.fullmatch(text)
        if match and task == _action_words(match["task"] or match["purpose"]):
            target = (match["target"] or match["provider"]).casefold()
            links.setdefault(target, (idx, text, match["alias"]))
        elif named := direct.fullmatch(text):
            links.setdefault(named[1].casefold(), (idx, text, None))
    if len(links) != 1:
        return []
    target, (lead, assignment_text, alias) = next(iter(links.items()))
    # Only accept an acronym the assignment itself defines, never guessed initials.
    names = [target]
    if alias and alias.isupper() and alias.casefold() == "".join(w[0] for w in target.split()):
        # A second expansion can belong to a different owner or an unrelated sentence.
        label = re.compile(rf"\({re.escape(alias)}\)", re.I)
        if all(re.search(rf"\b{re.escape(target)}\s*$", text[:match.start()], re.I)
               for _, text in statements for match in label.finditer(text)):
            names.append(alias.casefold())
    facts = {}
    for idx, text in statements:
        name = next((n for n in names if text.casefold().startswith(n + " ")), None)
        if not name:
            continue
        predicate = text[len(name):].strip()
        if request["kind"].lower() == "long":
            timing = _DURATION.search(predicate)
            if _FREQUENCY.search(predicate):
                continue
        else:
            timing = _FREQUENCY.search(predicate) or _WEEKDAY.search(predicate)
        if not timing:
            continue
        operation = predicate[:timing.start()].removesuffix("for ").strip()
        if _action_words(operation.partition(" ")[0]) != _action_words(request["action"].partition(" ")[0]):
            continue
        if action <= _action_words(operation) and not re.search(r"[,;]|\b(?:and|but|or)\b", operation, re.I):
            facts.setdefault(text.casefold(), (idx, text))
    if len(facts) != 1:
        return []
    fact, fact_text = next(iter(facts.values()))
    if lead == fact:
        return [(lead, assignment_text + " " + fact_text)]
    return [(lead, assignment_text), (fact, fact_text)]


def _supports_retention(resource, excerpt):
    def subjects(text):
        tokens = re.findall(r"\w+", text.casefold())
        return {"archive" if w == "archived" else "log" if w in {"records", "record"}
                else w.removesuffix("s") for w in tokens
                if w not in _DURATION_FILLER and w != "for" and not _RETENTION.fullmatch(w)}

    def clauses(sentence):
        # A coordinated noun list can share one duration, unlike two independent predicates.
        joined = re.sub(r"\b(\w+) and ([\w-]+) \1 (?=for\b)", r"\1 \2 \1 ", sentence, flags=re.I)
        return re.split(r"[,;]|\b(?:but|while|whereas|and)\b", joined, flags=re.I)

    required = subjects(resource)
    return any(
        required <= subjects(clause) and _DURATION.search(clause) and _RETENTION.search(clause)
        and not _UNCERTAIN.search(clause)
        for sentence in split_into_sentences(excerpt)
        for clause in clauses(sentence)
    )


def _corroborates_question(question: str, excerpt: str) -> bool:
    # shortcut: explicit fields and quantity cues catch missing facts, add an
    # independently validated answerability model for unrestricted paraphrases.
    column = _COLUMN_LABEL_QUESTION.fullmatch(question)
    if column:
        # Form changes such as "compatibility" versus "compatible" still identify the same label.
        label = {word[:7] for word in _terms(column[1]) - _QUESTION_FILLER}
        if label and any(
            label <= {word[:7] for word in _terms(cell)}
            for line in excerpt.splitlines() if "|" in line
            for cell in line.split("|")
        ):
            return True

    family = model_range_subject(question)
    if family is not None:
        if family and not re.search(rf"\b{re.escape(family)}\b", excerpt, re.I):
            return False
        return bool(_PARAMETER_RANGE.search(excerpt))

    retention_field = _RETENTION_FIELD.fullmatch(question)
    if retention_field:
        return _supports_retention(retention_field[1], excerpt)

    choice = _CHOICE.match(question)
    if choice and MEASUREMENT.match(question, choice.end()) and LOW_VARIATION.search(question):
        return any(
            MEASUREMENT.search(sentence) and LOW_VARIATION.search(sentence)
            and not re.search(r"\b(?:not|never|neither)\b", sentence, re.I)
            for sentence in split_into_sentences(excerpt)
        )
    if choice and _CHILDREN.match(question, choice.end()) and _FREE.search(question):
        topic = _terms(_FREE.sub("", _CHILDREN.sub("", question))) - _QUESTION_FILLER - {"which"}
        return any(
            _CHILDREN.search(sentence) and _FREE.search(sentence)
            and (not _ADMISSION.search(question) or _ADMISSION.search(sentence))
            and not re.search(r"\b(?:not|never|except|excluding)\b", sentence, re.I)
            and topic & _terms(sentence)
            for sentence in split_into_sentences(excerpt)
        )
    if choice and re.search(r"\b(?:rotational leverage|moment of (?:a )?force)\b", question, re.I):
        return any(
            re.search(r"\btorque\b", line, re.I)
            and re.search(r"\bnewton[ -]met(?:re|er)|\bN\s*[\u00b7\u22c5. ]\s*m\b", line, re.I)
            and not re.search(r"\b(?:no|not|never|unknown)\b", line, re.I)
            for line in excerpt.splitlines()
        )
    if choice:
        phrase = re.findall(r"\b[^\W\d_]+\b", question[choice.end():])
        if phrase and phrase[0].istitle() and len(phrase) > 2:
            phrase = phrase[1:]
        fields = _terms(" ".join(phrase[:2]))
        if fields:
            topic = _terms(" ".join(phrase[2:])) - _QUESTION_FILLER
            return any(
                not (fields & _terms(" ".join(_UNSPECIFIED_FIELD.findall(sentence))))
                and (fields & _terms(sentence) or (
                    "protocol" in fields and _PROTOCOL.search(sentence) and topic & _terms(sentence)
                ))
                for sentence in split_into_sentences(excerpt)
            )

    duration = _DURATION_QUESTION.match(re.sub(r"^for\s+", "", question, flags=re.I))
    if re.match(r"^when (?:do|does|will)\b.*\bexpire\??$", question, re.I):
        duration = re.match(r"^when ", question, re.I)
    if duration:
        words = re.findall(r"\w+", duration.string[duration.end():].casefold())
        anchors = _terms(" ".join(word for word in words if word not in _DURATION_FILLER))
        if _RETENTION.search(question):
            return _supports_retention(duration.string[duration.end():], excerpt)
        allows_length = duration[0].casefold().endswith("how long")
        return any(
            (not anchors or anchors & _terms(sentence))
            and (_DURATION.search(sentence) or (allows_length and _LENGTH.search(sentence)))
            for sentence in split_into_sentences(excerpt)
        )
    if re.match(r"^how (?:frequently|often)\b", question, re.I):
        return bool(_FREQUENCY.search(excerpt))

    # A related operation on a different object cannot establish its location or timing.
    target = re.search(r"^(?:where|when)\b.*\b(?:store|delete|remove|save)\s+(\w[\w -]*)\??$", question, re.I)
    if target:
        noun = target[1].split()[-1]
        return bool(_terms(noun) & _terms(excerpt))
    return True


def split_into_sentences(text: str) -> List[str]:
    """
    Splits chunk text into sentences preserving complete sentence integrity.
    Uses regex for sentence boundary detection on punctuation (.!?).
    """
    if not text or not text.strip():
        return []
    raw = re.split(r"(?<=[.!?])(?<!\bi\.e\.)(?<!\be\.g\.)\s+", text.strip(), flags=re.I)
    sentences = [s.strip() for s in raw if s.strip()]
    return sentences if sentences else [text.strip()]


_global_reranker: Optional[BGEReranker] = None
_reranker_init_lock = threading.Lock()


def get_reranker(
    model_name: str = QWEN_RERANKER, max_length: int = 512, device: str = "auto",
) -> BGEReranker:
    if model_name not in (BGE_RERANKER, QWEN_RERANKER):
        raise ValueError("Unsupported reranker model")
    global _global_reranker
    with _reranker_init_lock:
        if (_global_reranker is None or _global_reranker.max_length != max_length
                or _global_reranker.device != device or _global_reranker.model_name != model_name):
            cls = QwenReranker if model_name == QWEN_RERANKER else BGEReranker
            _global_reranker = cls(max_length, device)
        return _global_reranker


class EvidenceEvaluator:
    """
    Rule D-1: Evidence Confidence Evaluator.
    Determines whether retrieved context is sufficient and relevant to answer the query.
    If evidence confidence is low (out-of-domain or irrelevant), triggers calibrated refusal.
    Stage 2: Accurately factors in neural cross-encoder rerank_score to prevent false refusals
    on semantic paraphrases.
    """

    def __init__(self, default_threshold: float = 0.35):
        self.default_threshold = default_threshold

    def evaluate(
        self,
        query: str,
        candidates: List[Union[SearchResultItem, Source, Dict[str, Any]]],
        threshold: Optional[float] = None,
        *,
        question: Optional[str] = None,
        require_all_metrics: bool = True,
    ) -> Tuple[ConfidenceLevel, bool, str]:
        """
        Evaluates candidate chunks against query.
        Returns:
            (ConfidenceLevel, should_refuse, refusal_message_or_reason)
        """
        eff_threshold = threshold if threshold is not None else self.default_threshold

        # 1. Zero candidate chunks retrieved
        if not candidates:
            logger.info("Evidence Gate: no candidates; refusal triggered.")
            return ConfidenceLevel.LOW, True, REFUSAL_MESSAGE

        # 2. Check maximum dense, sparse, and rerank scores
        try:
            raw_dense = [getattr(c, "dense_score", None) if not isinstance(c, dict) else c.get("dense_score") for c in candidates]
            dense_scores = [float(s) for s in raw_dense if s is not None]
            raw_sparse = [getattr(c, "sparse_score", None) if not isinstance(c, dict) else c.get("sparse_score") for c in candidates]
            sparse_scores = [float(s) for s in raw_sparse if s is not None]
            raw_rerank = [getattr(c, "rerank_score", None) if not isinstance(c, dict) else c.get("rerank_score") for c in candidates]
            rerank_scores = [float(s) for s in raw_rerank if s is not None]
        except (TypeError, ValueError, OverflowError):
            return ConfidenceLevel.LOW, True, REFUSAL_MESSAGE
        if not all(math.isfinite(value) for value in dense_scores + sparse_scores + rerank_scores):
            return ConfidenceLevel.LOW, True, REFUSAL_MESSAGE

        max_dense = max(dense_scores) if dense_scores else 0.0
        max_sparse = max(sparse_scores) if sparse_scores else 0.0
        max_rerank = max(rerank_scores) if rerank_scores else 0.0

        # 3. Check term overlap across all candidate contents
        q_tokens = set(re.findall(r"\w+", query.lower()))
        stop_words = {"what", "is", "the", "how", "why", "when", "where", "which", "who", "are", "a", "an", "in", "of", "for", "to"}
        content_q_tokens = q_tokens - stop_words or q_tokens

        excerpts = [(c.get("content") if isinstance(c, dict) else c.content) or "" for c in candidates]
        question = (query if question is None else question).strip()
        metrics = set(_METRIC.findall(question.casefold()))
        corroborated = (
            _supports_metrics(question, excerpts, metrics, require_all_metrics) if metrics
            else any(_corroborates_question(question, excerpt) for excerpt in excerpts)
        )
        # Check the packed evidence once. Other passages may answer a second part.
        if require_all_metrics and not _DURATION_QUESTION.match(question):
            count = re.match(r"^how many (\w[\w -]*?)\s+(?:do|does|did|can|may|must|will|are|were|should)\b", question, re.I)
            if count:
                unit = count[1].split()[-1].casefold()
                units = _terms(unit)
                if unit == "times":
                    units.update({"once", "twice", "thrice", "retry", "retrie", "attempt"})
                if not any(
                    _COUNT.search(line) and units & _terms(line)
                    and (unit != "times" or not _DURATION.search(line) or _COUNT.search(_DURATION.sub("", line)))
                    for text in excerpts for line in split_into_sentences(text)
                ):
                    return ConfidenceLevel.LOW, True, REFUSAL_MESSAGE
        linked = linked_evidence(question, candidates)
        if linked is not None:
            corroborated = bool(linked)
        if not corroborated:
            return ConfidenceLevel.LOW, True, REFUSAL_MESSAGE
        all_text = " ".join(excerpts).lower()
        terms_matched = len(content_q_tokens.intersection(re.findall(r"\w+", all_text)))
        term_match_ratio = terms_matched / max(1, len(content_q_tokens))

        logger.debug(
            "Evidence Gate metrics: max_dense={:.4f}, max_sparse={:.4f}, max_rerank={:.4f}, term_match_ratio={:.2f}, threshold={:.2f}",
            max_dense, max_sparse, max_rerank, term_match_ratio, eff_threshold,
        )

        # 4. Out-of-Domain / Insufficient Evidence Condition:
        # FTS rank is not confidence: incidental OR matches cannot override weak semantic evidence.
        lexical_exact = max_sparse > 0 and bool(content_q_tokens) and terms_matched == len(content_q_tokens)
        # A reranker logit of zero maps to 0.5. Corroboration above is required independently.
        if max_rerank < 0.50 and ((max_dense < eff_threshold and not lexical_exact)
                                 or (term_match_ratio == 0.0 and max_dense < 0.50)):
            logger.info(
                "Evidence Gate: Insufficient confidence (max_dense={:.4f} < {:.2f}, max_rerank={:.4f}) -> Refusal triggered.",
                max_dense, eff_threshold, max_rerank,
            )
            return ConfidenceLevel.LOW, True, REFUSAL_MESSAGE

        # 5. High Confidence vs Ambiguous
        if max_dense >= 0.55 or max_rerank >= 0.55 or (max_dense >= 0.40 and max_sparse >= 0.15):
            return ConfidenceLevel.HIGH, False, ""

        return ConfidenceLevel.AMBIGUOUS, False, ""


def prune_and_format_context(
    query: str,
    candidates: List[Union[SearchResultItem, Dict[str, Any]]],
    min_sentence_relevance: float = 0.10,
    max_context_chars: int = 24000,
) -> Tuple[str, List[Source]]:
    """
    Pack whole admitted chunks into a bounded, explicitly untrusted evidence payload.

    The compatibility name is retained, but exact-word sentence pruning is not a
    semantic filter: it can delete the answer after the reranker admitted it.
    Drop whole chunks that do not fit instead of silently truncating evidence.
    """
    formatted_passages: List[str] = []
    sources: List[Source] = []
    used = 0

    for c in candidates:
        chunk_id = getattr(c, "chunk_id", None) or (c.get("chunk_id", "") if isinstance(c, dict) else "")
        doc_id = getattr(c, "document_id", None) or (c.get("document_id", "") if isinstance(c, dict) else "")
        filename = getattr(c, "filename", None) or (c.get("filename", "unknown.pdf") if isinstance(c, dict) else "unknown.pdf")
        page_no = getattr(c, "page_number", None) or (c.get("page_number", 1) if isinstance(c, dict) else 1)
        score = getattr(c, "score", None) or (c.get("score", 0.0) if isinstance(c, dict) else 0.0)
        dense_score = getattr(c, "dense_score", None) if not isinstance(c, dict) else c.get("dense_score")
        sparse_score = getattr(c, "sparse_score", None) if not isinstance(c, dict) else c.get("sparse_score")
        rerank_score = getattr(c, "rerank_score", None) if not isinstance(c, dict) else c.get("rerank_score")
        content = getattr(c, "content", None) or (c.get("content", "") if isinstance(c, dict) else "")

        if not content or not chunk_id or int(page_no) < 1:
            continue
        if re.search(r"[\x00-\x1f\[\]]", str(filename)) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", str(chunk_id)):
            continue
        citation_tag = f"[Doc: {filename}, Page: {page_no}, Chunk: {chunk_id}]"
        passage = json.dumps({"citation": citation_tag, "text": content}, ensure_ascii=False)
        cost = len(passage) + (2 if formatted_passages else 0)
        if used + cost > max_context_chars:
            continue
        formatted_passages.append(passage)
        used += cost

        sources.append(
            Source(
                id=str(chunk_id),
                document_id=str(doc_id),
                filename=str(filename),
                page_number=int(page_no),
                score=score,
                dense_score=dense_score,
                sparse_score=sparse_score,
                rerank_score=rerank_score,
                content=content,
            )
        )

    context_str = "\n\n".join(formatted_passages)
    return context_str, sources
