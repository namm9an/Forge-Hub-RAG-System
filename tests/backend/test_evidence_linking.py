"""Cross-passage support requires both the assignment and its matching schedule."""
import pytest
from app import chat, retrieval
from app.config import Settings
from app.gating import EvidenceEvaluator, prune_and_format_context

ASK = "Which service signs packages for Harbor, and how often does that service rotate the signing keys?"
LEAD = "Harbor delegates package signing to Kestrel Bridge."
FACT = "Kestrel Bridge rotates its package signing keys every 45 days."


def item(key, text):
    return dict(chunk_id=key, document_id=key, filename=key+".pdf", page_number=1,
                content=text, dense_score=.77, rerank_score=.93)


@pytest.mark.parametrize("question,lead,fact", [
    (ASK, LEAD, FACT),
    ("Who processes refunds for Delta and how often do they send statements?",
     "Azure Office processes refunds for Delta.", "Azure Office sends statements monthly."),
    ("Which team reviews invoices for Grove and how often does it publish reports?",
     "Grove delegates invoice reviews to Ruby Team.", "Ruby Team publishes reports every Friday."),
    ("Which vendor handles backups for Northwind, and how long does it retain snapshots?",
     "Northwind uses Cloud Lake for backups.", "Cloud Lake retains snapshots for 12 weeks."),
])
async def test_joint_support_survives_packing_in_both_orders(question, lead, fact):
    for order in [[item("a", lead), item("b", fact)], [item("b", fact), item("a", lead)]]:
        distractor = item("c", "Other Corp rotates signing keys every 90 days.")
        kept = await chat._focus_candidates(question, [distractor, *order], Settings(), None, None)
        _, sources = prune_and_format_context(question, kept)
        assert {s.id for s in sources} == {"a", "b"}
        assert not EvidenceEvaluator().evaluate(question, sources)[1]
        assert EvidenceEvaluator().evaluate(question, sources[:1])[1]
        assert EvidenceEvaluator().evaluate(question, sources[1:])[1]


@pytest.mark.parametrize("lead,fact", [
    ("Atlas delegates package signing to Kestrel Bridge.", FACT),
    ("Harbor does not delegate package signing to Kestrel Bridge.", FACT),
    ("Harbor delegates invoice signing to Kestrel Bridge.", FACT),
    (LEAD, "Merlin rotates package signing keys every 45 days."),
    (LEAD, "Kestrel Bridge rotates its database passwords every 45 days."),
    (LEAD, "Kestrel Bridge audits package signing keys every 45 days."),
    (LEAD, "Kestrel Bridge rotates signing keys. Archives expire every 45 days."),
    (LEAD, "Kestrel Bridge may rotate signing keys every 45 days."),
    (LEAD, "Kestrel Bridge does not rotate signing keys every 45 days."),
    (LEAD, "Kestrel Bridge rotates signing keys after an incident."),
    (LEAD, "Kestrel Bridge asks another firm to rotate signing keys every month."),
])
def test_no_spurious_bridge(lead, fact):
    assert EvidenceEvaluator().evaluate(ASK, [item("x", lead), item("y", fact)])[1]


def test_ambiguous_or_low_support_links_fail_closed():
    for extra in ("Harbor delegates package signing to Iris.", "Kestrel Bridge rotates signing keys weekly."):
        assert EvidenceEvaluator().evaluate(ASK, [item("a", LEAD), item("b", FACT), item("c", extra)])[1]
    for score in (0.01, float("nan")):
        assert EvidenceEvaluator().evaluate(ASK, [item("a", LEAD), dict(item("b", FACT), rerank_score=score)])[1]


async def test_shortlist_only_unique_pairs_and_require_both_neural_scores(monkeypatch):
    async def no_pairs(*args):
        return set()
    monkeypatch.setattr(retrieval, "_semantic_duplicate_pairs", no_pairs)

    class Probe:
        def rerank(self, query, candidates):
            self.seen = [row["chunk_id"] for row in candidates]
            return [dict(row, rerank_score=0.01 if row["chunk_id"] == "b" else .95) for row in candidates]

    ranker = Probe()
    candidates = [item(str(i), f"Other service number {i}") for i in range(8)]
    candidates += [item("a", LEAD), item("b", FACT)]
    for row in candidates:
        row.pop("rerank_score")
    async def rank(question):
        return await chat._rank_parent_candidates(
            ranker, Settings(), query=question, candidates=candidates, top_k=5, session_id="s", user_id="u")
    ranked = await rank(ASK)
    assert ranker.seen == ["a", "b"]
    assert not await chat._focus_candidates(ASK, ranked, Settings(), ranker, None)
    await rank("Which documents describe signing?")
    assert len(ranker.seen) == 10
    candidates.append(item("ambiguous", "Harbor delegates package signing to Orion."))
    await rank(ASK)
    assert len(ranker.seen) == 11

@pytest.mark.parametrize("score", [0.01, float("nan")], ids=["weak", "invalid"])
def test_unsupported_assignment_cannot_borrow_a_strong_schedule_score(score):
    lead = dict(item("assignment", LEAD), rerank_score=score)
    fact = item("schedule", FACT)
    for candidates in ([lead, fact], [fact, lead]):
        assert EvidenceEvaluator().evaluate(ASK, candidates)[1]

@pytest.mark.parametrize("alias", ["KB", "Kestrel Bridge"])
def test_explicit_acronym_links_the_named_service_to_its_schedule(alias):
    from app.gating import linked_evidence

    lead = item("a", "Harbor delegates package signing to Kestrel Bridge (KB).")
    fact = item("b", f"{alias} rotates its package signing keys every 45 days.")
    assert linked_evidence(ASK, [lead, fact]) == [(0, lead["content"]), (1, fact["content"])]
    assert not linked_evidence(ASK, [lead, item("c", "KB Labs rotates its package signing keys weekly.")])
    ambiguous = item("d", "Harbor delegates package signing to Kite Bank (KB).")
    assert not linked_evidence(ASK, [lead, ambiguous, fact])


@pytest.mark.parametrize("shortlist", [True, False])
def test_acronym_collision_outside_the_assignment_stops_linking(shortlist):
    from app.gating import linked_evidence

    lead = item("a", "Harbor delegates package signing to Kestrel Bridge (KB).")
    fact = item("b", "Kite Bank (KB) is a provider. KB rotates its package signing keys weekly.")
    for pair in ([lead, fact], [fact, lead]):
        assert linked_evidence(ASK, pair, shortlist=shortlist) == []
