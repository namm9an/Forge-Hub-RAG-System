"""Retention disagreements and quantity-preserving deduplication."""
import pytest
from app import retrieval
from app.conflicts import conflicting_claims
from app.gating import prune_and_format_context
from app.schemas import Source


def item(key, text):
    return dict(chunk_id=key, document_id=key, filename=key+".pdf", page_number=1,
                content=text, dense_score=.77, rerank_score=.93)


async def test_conflict_survives_semantic_collapse(monkeypatch):
    async def similar(ids, session_id, user_id):
        return {frozenset(ids)}
    monkeypatch.setattr(retrieval, "_semantic_duplicate_pairs", similar)
    docs = [item(str(days), f"The Orion service retains audit logs for {days} days.") for days in (30, 90)]
    kept = await retrieval.deduplicate_ranked_candidates(docs, top_k=5, session_id="s", user_id="u")
    assert len(kept) == 2
    question = "Do both documents agree on how long Orion retains audit logs?"
    _, sources = prune_and_format_context(question, kept)
    assert len(conflicting_claims(question, sources)) == 2


@pytest.mark.parametrize("other,conflict", [
    ("Pine keeps records for 48 hours.", False),
    ("Pine keeps records for 3 days.", True),
    ("Pine keeps invoices for 3 days.", False),
    ("Oak keeps records for 3 days.", False),
    ("Pine may keep records for 3 days.", False),
    ("Pine does not keep records for 3 days.", False),
])
def test_retention_scope(other, conflict):
    sources = [Source(id="a", document_id="a", content="Pine keeps records for 2 days."),
               Source(id="b", document_id="b", content=other)]
    assert bool(conflicting_claims("How long does Pine keep records?", sources)) == conflict


@pytest.mark.parametrize("change,expected", [
    ("The batch limit is 32 jobs. Revision 9.", 1),
    ("The batch limit is 64 jobs. Revision 1.", 2),
    ("The batch limit is 32 requests. Revision 1.", 2),
])
async def test_preserve_quantities_ignore_revision_numbers(monkeypatch, change, expected):
    async def similar(ids, session_id, user_id):
        return {frozenset(ids)}
    monkeypatch.setattr(retrieval, "_semantic_duplicate_pairs", similar)
    rows = [item("one", "The batch limit is 32 jobs. Revision 1."), item("two", change)]
    assert len(await retrieval.deduplicate_ranked_candidates(
        rows, top_k=5, session_id="s", user_id="u")) == expected

@pytest.mark.parametrize("other", [
    "Compression lowers latency under load.",
    "Compression reduced latency under load.",
])
def test_opposite_effects_on_the_same_outcome_in_the_same_conditions(other):
    sources = [Source(id="a", document_id="a", content="Compression increases latency under load."),
               Source(id="b", document_id="b", content=other)]
    assert len(conflicting_claims("Does compression affect latency under load?", sources)) == 2


@pytest.mark.parametrize("other", [
    "Compression may reduce latency under load.",
    "Compression reduces latency when idle.",
    "Compression reduces latency under load in adults.",
    "Compression reduces latency under load only if enabled.",
    "Compression reduces memory under load.",
])
def test_different_or_uncertain_experimental_conditions_are_not_conflicts(other):
    sources = [Source(id="a", document_id="a", content="Compression increases latency under load."),
               Source(id="b", document_id="b", content=other)]
    assert not conflicting_claims("Does compression affect latency under load?", sources)


@pytest.mark.parametrize("other,expected", [
    ("In adult mice, compound X lowers marker M.", True),
    ("Compound X reduced marker M among adult mice.", True),
    ("Compound X decreased marker M by 8% in adult mice.", True),
    ("In adult mice, compound X raises marker M.", False),
    ("In adult rats, compound X lowers marker M.", False),
    ("Compound X lowers marker M in juvenile mice.", False),
    ("Compound X lowers marker N in adult mice.", False),
    ("Compound Y lowers marker M in adult mice.", False),
    ("Compound X could lower marker M in adult mice.", False),
])
def test_scientific_population_and_endpoint_are_preserved(other, expected):
    a = Source(id="a", document_id="a", content="Compound X increases marker M in adult mice.")
    b = Source(id="b", document_id="b", content=other)
    for pair in ([a, b], [b, a]):
        result = conflicting_claims("Does compound X affect marker M in adult mice?", pair)
        assert [quote for _, quote in result] == ([s.content for s in pair] if expected else [])


@pytest.mark.parametrize("query", [
    "Does compound X affect marker M in adult rats?",
    "Does compound X affect marker M for adult rats?",
    "Does marker M affect compound X in adult mice?",
    "Does compound Y affect marker M in adult mice?",
    "Does compound X affect marker N in adult mice?",
])
def test_two_matching_claims_still_need_to_match_the_requested_scope(query):
    pair = [Source(id=v, document_id=v, content=f"Compound X {v} marker M in adult mice.")
            for v in ("raises", "lowers")]
    assert not conflicting_claims(query, pair)


def test_shared_acronym_does_not_establish_agent_identity():
    pair = [Source(id="a", document_id="a", content="Copper Blue (CB) was used. CB raises marker M."),
            Source(id="b", document_id="b", content="Cobalt Brown (CB) was used. CB lowers marker M.")]
    assert not conflicting_claims("Does CB affect marker M?", pair)


def test_single_letter_agent_is_not_an_article():
    pair = [Source(id=v, document_id=v, content=f"Agent A {v} marker M in adult mice.")
            for v in ("raises", "lowers")]
    assert conflicting_claims("Does agent A affect marker M in adult mice?", pair)
    assert not conflicting_claims("Does agent B affect marker M in adult mice?", pair)


@pytest.mark.parametrize("question,population,expected", [
    ("Does compound X affect marker M in adult rats?", "", False),
    ("Among adult rats, does compound X affect marker M?", "", False),
    ("Does compound X affect marker M?", " in adult mice", True),
    ("Does compound X affect marker M among adult mice?", " in adult mice", True),
    ("Does compound X affect marker M for adult mice?", " in adult mice", True),
    ("Is marker M affected by compound X in adult mice?", " in adult mice", True),
    ("In adult mice, does compound X affect marker M?", " in adult mice", True),
    ("Does compound X affect marker M?", "", True),
])
def test_broad_question_allows_a_scoped_pair_but_specific_group_requires_evidence(question, population, expected):
    pair = [Source(id=v, document_id=v, content=f"Compound X {v} marker M{population}.")
            for v in ("raises", "lowers")]
    for order in (pair, pair[::-1]):
        result = conflicting_claims(question, order)
        assert [quote for _, quote in result] == ([s.content for s in order] if expected else [])
