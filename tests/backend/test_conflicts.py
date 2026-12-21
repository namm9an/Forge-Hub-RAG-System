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
