"""Compare explicit claims in admitted passages from different documents."""
import re
from datetime import date
from decimal import Decimal

from .gating import NUMBER_WORDS, split_into_sentences
from .schemas import Source

_HOURS = {"week": 168, "day": 24, "hour": 1}
_CLAIM = re.compile(
    r"(?:the )?([\w][\w /'-]{0,118}?) (?:is|lasts?|expires? after|ends? after|costs?) "
    r"(?:(\d{4}-\d{2}-\d{2})|([a-z]+|\d{1,12}(?:\.\d{1,8})?) (weeks?|days?|hours?|credits?|percent))\.?"
)
_FILLER = set("a an the of for to in on is what which how long many much do does are can i my".split())
_SCOPE = re.compile(r"\b(?:(?:plan|tier|pass|version|region|section) [\w.-]+|(?:19|20)\d\d)\b")
_DIRECTION = re.compile(r"([\w][\w -]{0,80}) (increase[ds]?|decrease[ds]?|raise[ds]?|lower(?:ed|s)?|reduce[ds]?) ([\w][\w -]{0,80})\.?")
_POLARITY = re.compile(
    r"([\w][\w -]{0,80}?) (is|are|was|were|can)(?: (not))? "
    r"((?:associated with|correlated with|effective|significant|reproducible|predictable|be predicted|be reproduced)\b[\w -]{0,80})\.?"
)
_COMPARE = re.compile(r"\b(?:compare|agree|disagree|differ|conflict|contradict|debate|competing)\b", re.I)
_ALTERNATIVE = re.compile(
    r"\b(?:alternative|competing) explanation for (?:the )?([a-z][\w -]{2,70}?)(?=[:;,]|\s+(?:is|involves)\b)"
)
_ASSERTION = re.compile(
    r"^(?:thus, |therefore, |we (?:show|find) that )?(?:the )?([a-z][\w -]{2,70}?) "
    r"(?:(?:can|cannot) be predicted|(?:would|could) (?:not )?have been (?:\w+ly )?predicted|"
    r"arises? from|results? from|(?:is|are) (?:caused|driven|explained) by)\b"
)


def asks_to_compare_documents(question: str) -> bool:
    return bool(_COMPARE.search(question) and re.search(r"\b(?:papers|studies|documents|reports|pdfs)\b", question, re.I))


_RETENTION_CLAIM = re.compile(
    r"(?:the )?([\w][\w /'-]{0,85}?) (?:keeps?|retains?|stores?) "
    r"([\w][\w /'-]{0,85}?) for ([a-z]+|\d{1,12}(?:\.\d{1,8})?) (weeks?|days?|hours?)\.?"
)
_QUALIFIER = re.compile(r"\b(?:not|never|may|might|could|can|should|must|if|unless|except|typically|usually)\b")
_QUANTITY = re.compile(
    r"(?<!\w)[+-]?\d+(?:[.,]\d+)*\s*(?:%|(?:[kmgt]?i?b|[kmgt]?bytes?|ms|seconds?|minutes?|hours?|"
    r"days?|weeks?|months?|years?|credits?|percent|requests?|tokens?|jobs?|users?|cores?|dollars?)\b)", re.I,
)


def _claim(sentence):
    text = " ".join(sentence.casefold().split())
    # Keep the experimental group in the comparison key regardless of clause order.
    effect = re.sub(r"^(?:in|among) ([\w -]{1,60}), (.+?)\.?$", r"\2 in \1", text)
    effect = re.sub(r" by \d+(?:\.\d+)?(?:%| percent)(?=[ .]|$)", "", effect)
    direction = _DIRECTION.fullmatch(effect.replace(" among ", " in "))
    if direction and not _QUALIFIER.search(text) and not re.search(
        r"\b(?:whether|no|does|did|possibly|sometimes|probably|would|only|suggests?|appears?)\b", text
    ):
        subject, verb, outcome = direction.groups()
        return (f"{subject} {outcome}", ("direction", subject)), verb.startswith(("increase", "raise"))
    polarity = _POLARITY.fullmatch(text.replace(" cannot ", " can not "))
    if polarity and not re.search(r"\b(?:if|whether|no|never|unless|only)\b", text):
        subject, verb, negated, predicate = polarity.groups()
        return (f"{subject} {predicate}", (verb, subject)), bool(negated)
    match = _CLAIM.fullmatch(text)
    if match:
        subject, stamp, number, unit = match.groups()
    else:
        retention = _RETENTION_CLAIM.fullmatch(text)
        if not retention or _QUALIFIER.search(text):
            return None
        owner, resource, number, unit = retention.groups()
        subject, stamp = f"{owner} retention of {resource}", None
    if stamp:
        try:
            return (subject, "date"), date.fromisoformat(stamp)
        except ValueError:
            return None
    if number.isalpha() and number not in NUMBER_WORDS:
        return None
    value = Decimal(NUMBER_WORDS.get(number, number))
    unit = unit.removesuffix("s")
    if unit in _HOURS:
        return (subject, "duration"), value * _HOURS[unit]
    return (subject, unit), value


def _reading_text(sentence: str) -> str:
    # Match across PDF line breaks, but quote only the original text.
    return " ".join(re.sub(r"(?<=\w)-\s+(?=\w)", "", sentence.casefold()).split())


def claim_signatures(content: str) -> set:
    # Protect changed quantities even when no typed contradiction can be proved.
    claims = {("quantity", re.sub(r"\s+", "", m[0].casefold())) for m in _QUANTITY.finditer(content)}
    for sentence in split_into_sentences(content):
        if claim := _claim(sentence):
            claims.add(claim)
        text = _reading_text(sentence)
        if _ALTERNATIVE.search(text) or _ASSERTION.match(text):
            claims.add(text)
    return claims


def conflicting_claims(question: str, sources: list[Source]) -> list[tuple[Source, str]]:
    """Only compare matching subjects and units from different documents."""
    if len({s.document_id for s in sources if s.document_id}) < 2:
        return []
    requested = set(re.findall(r"\w+", question.casefold()))
    terms = requested - _FILLER
    query = " ".join(question.casefold().split())
    population = re.search(r"\b(?:in|among|for) ([\w -]+)(?:[,?.]|$)", query)
    relation = re.search(r"\b(?:affect|raise|lower|increase|decrease|reduce)s?\b", query)
    definitions = {}
    for doc in sources:
        for name, alias in re.findall(r"([\w -]{1,80}) \(([A-Z][A-Z0-9-]{1,11})\)", doc.content or ""):
            definitions.setdefault(alias.casefold(), set()).add(name.strip().casefold())
    requested_scope = set(_SCOPE.findall(question.casefold()))
    seen = {}
    for source in sources:
        if not source.document_id:
            continue
        for sentence in split_into_sentences(source.content or ""):
            claim = _claim(sentence)
            if not claim:
                continue
            key, value = claim
            if isinstance(key[1], tuple) and key[1][0] == "direction":
                agent = key[1][1]
                # Keep the population in the shared key and quotes. Only constrain it when asked.
                effect, _, group = key[0].partition(" in ")
                if population and population[1] != group:
                    continue
                if relation and not re.search(rf"\b{re.escape(agent)}\b", query[:relation.start()]):
                    continue
                required = set(re.findall(r"\w+", effect)) - {"the"}
                if not required <= requested or len(definitions.get(agent, ())) > 1:
                    continue
            scope = set(_SCOPE.findall(key[0]))
            if scope and requested_scope and not scope <= requested_scope:
                continue
            subject = set(re.findall(r"\w+", key[0])) - _FILLER
            field = re.split(r" (?:for|in|of) ", key[0], maxsplit=1)[0]
            if not set(field.split()) & terms:
                continue
            if not subject or len(subject & terms) < min(2, len(subject)):
                continue
            previous = seen.setdefault(key, (value, source, sentence))
            if previous[0] != value and previous[1].document_id != source.document_id:
                return [(previous[1], previous[2]), (source, sentence)]
    return []


def _explanation(text: str, match: re.Match) -> str:
    explanation = text[match.end():].strip(" .,;:")
    return re.sub(r"^(?:(?:is|involves) )?(?:the |an? )?", "", explanation)


def alternative_explanations(question: str, sources: list[Source]) -> list[tuple[Source, str]]:
    """Surface an explicit counterproposal for comparison, without claiming logical contradiction."""
    if not _COMPARE.search(question) or len({s.document_id for s in sources if s.document_id}) < 2:
        return []
    terms = set(re.findall(r"\w{4,}", question.casefold())) - {"compare", "papers", "agree", "documents"}
    alternatives = {}
    assertions = []
    for source in sources:
        if not source.document_id:
            continue
        for sentence in split_into_sentences(source.content or ""):
            text = _reading_text(sentence)
            if text.endswith("?"):
                continue
            if match := _ALTERNATIVE.search(text):
                if not re.search(r"\b(?:no|not|reject|rejected)\b", text[:match.start()]):
                    explanation = _explanation(text, match)
                    if explanation:
                        alternatives.setdefault(match[1], {})[source.document_id] = (source, sentence, explanation)
            elif match := _ASSERTION.match(text):
                assertions.append((match[1], source, sentence, _explanation(text, match)))
    for subject, source, sentence, explanation in assertions:
        proposals = alternatives.get(subject)
        if not proposals or source.document_id in proposals:
            continue
        for other, quote, alternative in proposals.values():
            if explanation == alternative:
                continue
            words = set(re.findall(r"\w+", (sentence + " " + quote).casefold()))
            if terms.intersection(subject.split()) or len(terms & words) >= 2:
                return [(source, sentence), (other, quote)]
    return []
