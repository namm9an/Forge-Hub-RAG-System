from app.gating import EvidenceEvaluator, REFUSAL_MESSAGE
import math
import pytest

@pytest.mark.parametrize("question, text, supported", [
    ("How many cores does the node need?", "The node has a 12 GB cache.", False),
    ("How many cores does the node need?", "The node needs four cores.", True),
    ("How many times may a client retry?", "Clients retry after 30 seconds.", False),
    ("How many times may a client retry?", "The client retries twice.", True),
    ("How often does the worker poll?", "A worker polls on startup.", False),
    ("How frequently does the worker poll?", "It polls every minute.", True),
    ("Where does the system store signing keys?", "It stores signed messages.", False),
    ("Where does the system store signing keys?", "Keys are held in a vault.", True),
    ("When does the service delete logs?", "It deletes temporary files.", False),
])
def test_requested_detail_must_be_present(question, text, supported):
    item = {"content": text, "dense_score": 0.98, "rerank_score": 0.99}
    assert EvidenceEvaluator().evaluate(question, [item])[1] is not supported

def test_large_lexical_rank_with_only_incidental_overlap_does_not_defeat_refusal():
    candidate = {"content": "Network route selection uses replicated routing tables.",
                 "dense_score": 0.05, "sparse_score": 10.0, "rerank_score": 0.001}
    _, refusal, message = EvidenceEvaluator().evaluate(
        "What is the fastest route for a giraffe to reach Mars?", [candidate])
    assert refusal is True
    assert message == REFUSAL_MESSAGE


def test_exact_technical_identifier_can_be_supported_lexically():
    candidate = {"content": "ERR_STORAGE_42 means the durable storage device is unavailable.",
                 "dense_score": 0.05, "sparse_score": 0.2, "rerank_score": 0.001}
    _, refusal, _ = EvidenceEvaluator().evaluate("ERR_STORAGE_42", [candidate])
    assert refusal is False


def test_table_header_can_answer_a_column_label_question():
    query = "Which column indicates GPL compatibility in the release table?"
    candidate = {"dense_score": 0.59, "rerank_score": 0.95}
    evaluator = EvidenceEvaluator()
    matched = dict(candidate, content="Release | Derived from | Year | Owner | GPL compatible?")
    unrelated = dict(candidate, content="Release | GPL version | OS compatible?")
    prose = dict(candidate, content="Some releases are GPL compatible.")
    explicit = dict(candidate, content="The GPL-compatible column tracks compatibility with the GPL.")
    assert evaluator.evaluate(query, [matched])[1] is False
    assert evaluator.evaluate(query, [unrelated])[1] is True
    assert evaluator.evaluate(query, [prose])[1] is True
    assert evaluator.evaluate(query, [explicit])[1] is False


@pytest.mark.parametrize("question, evidence", [
    ("Which encryption algorithm protects mail?", "Mail encryption uses AES-256."),
    ("What minimum Recall@10 is guaranteed?", "Guaranteed Recall@10 is 0.9."),
    ("What minimum Recall@10 is guaranteed?", "Recall@10 must be at least 0.90."),
    ("How long can the service hold a write lease?", "A write lease expires after 30 seconds."),
    ("How many days are audit events retained?", "The service retains audit events for 48 hours."),
    ("And how many days does it retain them?", "The archive retains logs for 42 days."),
    ("How long does it take?", "Rebuilding the database requires 45 seconds."),
    ("Which protocol protects archive replication?", "Archive replication uses mutual TLS."),
    ("How long is the Ethernet cable?", "The Ethernet cable is 5 meters long."),
    ("How long do we retain archived logs?", "Archive records are stored for 30 days."),
    ("Which compression format is used when the client protocol is unknown?",
     "Archive compression is Zstandard when the client protocol is unknown."),
])
def test_evidence_that_bears_the_requested_answer_remains_eligible(question, evidence):
    candidate = {"content": evidence, "dense_score": 0.9, "rerank_score": 0.99}
    assert EvidenceEvaluator().evaluate(question, [candidate])[1] is False


@pytest.mark.parametrize("question, evidence", [
    ("And which encryption algorithm protects the archive?", "The archive has a write-ahead log."),
    ("Which encryption algorithm protects the archive?", "Archive encryption is mandatory but the algorithm is unspecified."),
    ("How long is an archive session retained?", "An archive session sends a heartbeat every 10 seconds."),
    ("What minimum Recall@10 is guaranteed?", "The dashboard shows Recall@10."),
    ("What minimum Recall@10 is guaranteed?", "Recall@10 is not tracked, and latency is 12 ms."),
    ("Which encryption algorithm protects journal records?", "Journal records are stored locally."),
    ("What minimum Recall@5 is guaranteed?", "Search returns 48 candidates for Recall@5 reporting."),
    ("Which minimum document age does fusion enforce?", "Fusion combines scores from two rankings."),
    ("How long can a follower keep a read lease?", "Followers request a read lease from the leader."),
    ("Which broker topic receives outbox events?", "Outbox events are sent asynchronously."),
    ("How many days are old histogram buckets retained?", "Histogram buckets store latency samples."),
])
def test_related_field_or_value_without_answer_is_refused(question, evidence):
    candidate = {"content": evidence, "dense_score": 0.9, "rerank_score": 0.99}
    assert EvidenceEvaluator().evaluate(question, [candidate])[1:] == (True, REFUSAL_MESSAGE)


def test_preceding_question_does_not_impose_its_own_answer_fields():
    question = "What is its recovery phrase?"
    query = question + "\nPrevious user questions: What is minimum Recall@5?"
    candidate = {"content": "The recovery phrase is violet heron.", "dense_score": 0.9, "rerank_score": 0.99}
    assert EvidenceEvaluator().evaluate(query, [candidate], question=question)[1] is False


@pytest.mark.parametrize("field", ["dense_score", "sparse_score", "rerank_score"])
def test_nonfinite_evidence_cannot_be_admitted(field):
    candidate = {"content": "Network routing supports replicated server clusters.",
                 "dense_score": 0.8, "sparse_score": 0.2, "rerank_score": 0.8}
    candidate[field] = float("nan")
    _, refusal, _ = EvidenceEvaluator().evaluate("network routing", [candidate])
    assert refusal is True


@pytest.mark.parametrize("output", [[float("nan")], [], [float("inf")], [1., 2.]])
def test_invalid_neural_outputs_fail_closed(output, monkeypatch):
    from app.gating import get_reranker, NeuralRerankUnavailable
    ranker = get_reranker()
    monkeypatch.setattr(ranker, "_scores", lambda *args: output)
    with pytest.raises(NeuralRerankUnavailable):
        ranker.rerank("network", [{"content": "network routing"}])
    assert ranker.backend == "unavailable"


@pytest.mark.parametrize("question, text, supported", [
    ("Which young visitors can enter the zoo without paying?", "The zoo admits children for free.", True),
    ("Which minors receive free tickets at Orion?", "Orion offers complimentary tickets to children.", True),
    ("Which minors receive free tickets at Orion?", "Orion charges children for tickets.", False),
    ("Which minors receive free tickets at Orion?", "Orion offers free lunch to children.", False),
    ("Which children can enter Orion for free?", "Children are not admitted for free at Orion.", False),
    ("How long is the basic trial?", "The basic trial expires after thirty days.", True),
    ("Which young visitors can enter the zoo without paying?", "The zoo provides free parking.", False),
    ("Which encryption algorithm protects the archive?", "Children may visit the archive for free.", False),
])
def test_choice_paraphrases_keep_field_and_price_requirements(question, text, supported):
    evidence = {"content": text, "dense_score": 0.8, "rerank_score": 0.92}
    assert EvidenceEvaluator().evaluate(question, [evidence])[1] is not supported


def test_technical_search_preserves_question_and_explicit_operators():
    from app.bge import expand_terms
    q = "How to sort values from largest to smallest?"
    assert expand_terms(q).startswith(q)
    assert "descending" in expand_terms(q)
    for exact in ('"octets"', 'octets OR data', 'octets -bytes', 'Which version?', 'octets ' * 571):
        assert expand_terms(exact) == exact


@pytest.mark.parametrize("other, conflict", [
    ("The warranty lasts 30 days.", True),
    ("Warranty expires after two weeks.", False),
    ("Warranty is 336 hours.", False),
    ("Warranty is 14 credits.", False),
    ("Warranty is 15 days for students.", False),
    ("Extended warranty lasts 30 days.", False),
])
def test_compare_same_policy_across_distinct_documents(other, conflict):
    from app.conflicts import conflicting_claims
    from app.schemas import Source
    a = Source(id="1", document_id="a", content="Warranty lasts 14 days.")
    b = Source(id="2", document_id="b", content=other)
    assert bool(conflicting_claims("How long is the warranty?", [a, b])) == conflict
    assert not conflicting_claims("What is the delivery time?", [a, b])
    assert not conflicting_claims("Warranty?", [a, b.model_copy(update={"document_id": "a"})])


@pytest.mark.parametrize("evidence, supported", [
    ("Error is less noisy than accuracy across training runs.", True),
    ("The reported metric varies less across trials.", True),
    ("The measurement was not reported.", False),
    ("A less noisy room was used for the trial.", False),
    ("The metric was more variable across runs.", False),
])
def test_variability_question_needs_the_requested_comparison(evidence, supported):
    question = "Which measurement fluctuated less across trials?"
    candidate = {"content": evidence, "dense_score": 0.8, "rerank_score": 0.91}
    assert EvidenceEvaluator().evaluate(question, [candidate])[1] is not supported


def test_search_terms_preserve_named_subject_and_original_question():
    from app.bge import expand_terms
    question = "How big are the smallest and largest models in the Orion family?"
    assert "parameter" in expand_terms(question)
    assert expand_terms(question).startswith(question)
    assert expand_terms("How big is the largest island?") == "How big is the largest island?"
    q = "Which measurement varied less across experiments?"
    assert "less noisy" in expand_terms(q)
    assert "less noisy" not in expand_terms("Which measurement varied more?")


def test_different_explanations_require_two_relevant_documents():
    from app.conflicts import alternative_explanations
    from app.schemas import Source
    a = Source(id="a", document_id="a", content="Seasonal fluctuations are caused by rainfall.")
    b = Source(id="b", document_id="b", content=(
        "We propose an al- ternative explanation for seasonal fluctuations: sensor drift rather than rainfall."
    ))
    q = "Do the papers agree about seasonal fluctuations?"
    assert alternative_explanations(q, [a, b]) == [(a, a.content), (b, b.content)]
    assert alternative_explanations(q, [b, a]) == [(a, a.content), (b, b.content)]
    assert not alternative_explanations(q, [a, b.model_copy(update={"document_id": "a"})])
    assert not alternative_explanations("Compare the papers on salinity.", [a, b])
    assert not alternative_explanations("What is the date of the rainfall paper?", [a, b])
    assert not alternative_explanations(q, [a.model_copy(update={"content": "We measured seasonal fluctuations."}), b])
    assert not alternative_explanations(q, [b, b.model_copy(update={"document_id": "c"})])


@pytest.mark.parametrize("other, expected", [
    ("Insulation decreases heat loss.", True),
    ("Insulation increases heat loss.", False),
    ("Insulation decreases heat loss in winter.", False),
    ("Insulation may decrease heat loss.", False),
    ("Insulation decreases noise.", False),
    ("Poor insulation decreases heat loss.", False),
])
def test_directional_claims_keep_qualifiers(other, expected):
    from app.conflicts import conflicting_claims
    from app.schemas import Source
    a = Source(id="a", document_id="a", content="Insulation increases heat loss.")
    b = Source(id="b", document_id="b", content=other)
    assert bool(conflicting_claims("Does insulation affect heat loss?", [a, b])) == expected
    assert not conflicting_claims("What is the service interval?", [a, b])


@pytest.mark.parametrize("excerpt, supported", [
    ("Orion models range from 1 billion to 5 billion parameters.", True),
    ("Vega models range from 1 billion to 5 billion parameters.", False),
    ("Orion models use 1 billion parameters.", False),
    ("Orion has 1B parameters and trained on 6 billion tokens.", False),
    ("Orion has 1B, 2B, and 7B parameters.", True),
    ("Orion models trained on 2 billion to 7 billion tokens.", False),
])
def test_model_sizes_need_both_endpoints_and_the_named_family(excerpt, supported):
    q = "How big are the smallest and largest members of the Orion family?"
    candidate = {"content": excerpt, "dense_score": 0.85, "rerank_score": 0.99}
    assert EvidenceEvaluator().evaluate(q, [candidate])[1] is not supported


@pytest.mark.parametrize("left, right, expected", [
    ("Rainfall is correlated with yield.", "Rainfall is not correlated with yield.", True),
    ("Rainfall can be predicted from humidity.", "Rainfall cannot be predicted from humidity.", True),
    ("Rainfall can be predicted from humidity.", "Rainfall cannot be predicted from temperature.", False),
    ("Rainfall is predictable in June.", "Rainfall is not predictable in July.", False),
    ("Rainfall is predictable.", "Rainfall is not only predictable.", False),
])
def test_comparison_preserves_conditions(left, right, expected):
    from app.conflicts import conflicting_claims
    from app.schemas import Source
    a = Source(id="a", document_id="a", content=left)
    b = Source(id="b", document_id="b", content=right)
    assert bool(conflicting_claims("Compare rainfall, humidity, yield and predictability in June.", [a, b])) == expected


@pytest.mark.parametrize("query, expected", [
    ("How many groups were the hardest programming tasks split into?", "difficulty buckets"),
    ("At which difficulty did the task score fall short of forecasts?", "underperforming predictions"),
    ("What is the link between damaged octets and transcoding?", "bytes"),
])
def test_search_supplies_terminology_without_replacing_the_question(query, expected):
    from app.bge import expand_terms
    expanded = expand_terms(query)
    assert expanded.startswith(query) and expected in expanded


@pytest.mark.parametrize("query", [
    "How many groups visited the museum?",
    "Did sales fall short of the forecast?",
    'How many groups of "hardest coding tasks"?',
    "Count the groups.\nPrevious user questions: Which tasks were hard?",
    "How big are the smallest and largest scale models on this shelf?",
])
def test_unrelated_searches_keep_their_own_meaning(query):
    from app.bge import expand_terms
    assert expand_terms(query) == query


@pytest.mark.parametrize("question, statement, other, expected", [
    ("What is the annual fee for plan C?", "Annual fee for plan B is 40 credits.", "Annual fee for plan B is 60 credits.", False),
    ("How many days is the 2025 trial?", "Trial length in 2024 is 7 days.", "Trial length in 2024 is 21 days.", False),
    ("How long is the warranty?", "Warranty is not 14 days.", "Warranty is not 7 days.", False),
    ("Is the trend reproducible?", "The trend is reproducible.", "The trend is not reproducible.", True),
])
def test_claims_respect_the_requested_scope(question, statement, other, expected):
    from app.conflicts import conflicting_claims
    from app.schemas import Source
    a = Source(id="a", document_id="a", content=statement)
    b = Source(id="b", document_id="b", content=other)
    assert bool(conflicting_claims(question, [a, b])) == expected


def test_the_same_explanation_in_two_papers_is_not_an_alternative():
    from app.conflicts import alternative_explanations
    from app.schemas import Source
    a = Source(id="a", document_id="a", content="Seasonal fluctuations are caused by rainfall.")
    b = Source(id="b", document_id="b", content="An alternative explanation for seasonal fluctuations is rainfall.")
    assert not alternative_explanations("Compare seasonal fluctuations.", [a, b])


def test_claim_comparison_does_not_merge_question_topics():
    from app.conflicts import conflicting_claims
    from app.schemas import Source
    a = Source(id="a", document_id="a", content="Transit time is 7 days.")
    b = Source(id="b", document_id="b", content="Transit time is 5 days.")
    assert not conflicting_claims("What is the transit insurance fee?", [a, b])

@pytest.mark.parametrize("question", [
    "Which retention period applies to access logs?",
    "What is the retention period for access logs?",
    "What is the TTL of access logs?",
])
@pytest.mark.parametrize("text,supported", [
    ("Access logs expire after thirty days.", True),
    ("The system keeps access logs for 90 days.", True),
    ("Access logs are retained indefinitely.", True),
    ("Billing logs expire after thirty days.", False),
    ("Access logs are retained. Snapshots expire after a week.", False),
    ("Access logs are reviewed every 30 days.", False),
    ("Access logs do not expire after thirty days.", False),
    ("The retention period for access logs is unspecified.", False),
])
def test_retention_paraphrases_require_a_duration_for_the_requested_resource(question, text, supported):
    row = {"content": text, "dense_score": 0.98, "rerank_score": 0.99}
    assert EvidenceEvaluator().evaluate(question, [row])[1] is not supported


@pytest.mark.parametrize("question", [
    "How long does Juniper keep access logs?",
    "For how long are Juniper access logs retained?",
    "When do Juniper access logs expire?",
])
@pytest.mark.parametrize("text,expected", [
    ("Juniper retains access logs for 45 days.", True),
    ("Juniper access logs expire after six weeks.", True),
    ("Juniper retains billing logs for 45 days.", False),
    ("Cedar retains access logs for 45 days.", False),
    ("Juniper may retain access logs for 45 days.", False),
])
def test_retention_rewording_preserves_subject_and_object(question, text, expected):
    row = dict(content=text, dense_score=.96, rerank_score=.97)
    assert EvidenceEvaluator().evaluate(question, [row])[1] is not expected


@pytest.mark.parametrize("query,term", [
    ("How do I skip invalid bytes during decoding?", "decode errors ignore"),
    ("Which Unicode identifier maps a character?", "code point"),
    ("How can a string preserve backslashes literally?", "raw string"),
    ("What is the moment of a force?", "torque"),
])
def test_technical_alternates_only_expand_search(query, term):
    from app.bge import expand_terms
    assert term in expand_terms(query)
    assert expand_terms(f'"{query}"') == f'"{query}"'


def test_rotational_leverage_needs_the_quantity_and_unit_together():
    q = "Which unit expresses rotational leverage?"
    for text, accepted in [("Torque | newton metre | N m", True),
                           ("Torque unknown.\nWork | newton metre", False),
                           ("Force | newton", False)]:
        assert EvidenceEvaluator().evaluate(q, [dict(content=text, rerank_score=.99)])[1] is not accepted


@pytest.mark.parametrize("question,text,expected", [
    ("Which unit expresses rotational leverage?", "Torque | N\u00b7m", True),
    ("Which unit expresses rotational leverage?", "Torque is not measured in newton metres.", False),
    ("How long are access logs retained for?", "Access logs are retained 45 days.", True),
    ("How long does Juniper keep access logs?", "Juniper keeps access logs but billing logs expire after 30 days.", False),
    ("What is the TTL of access logs?", "Access logs are kept, while billing logs expire in 30 days.", False),
])
def test_matching_duration_or_unit_must_describe_the_requested_fact(question, text, expected):
    row = dict(content=text, dense_score=.96, rerank_score=.97)
    assert EvidenceEvaluator().evaluate(question, [row])[1] is not expected


@pytest.mark.parametrize("query,term", [
    ("How to preserve the relative order of tied entries?", "stable sort"),
    ("What number represents an individual glyph?", "code point"),
    ("How to unpack a fixed-length record into several names?", "sequence unpacking"),
    ("How do I get index and element pairs during iteration?", "enumerate"),
    ("How do I suppress a previous exception when rethrowing?", "exception chaining"),
])
def test_search_recovers_technical_vocabulary_without_changing_the_prompt(query, term):
    from app.bge import expand_terms
    assert term in expand_terms(query)
    assert expand_terms(query + " OR alternatives") == query + " OR alternatives"


@pytest.mark.parametrize("scope,accepted", [
    ("retains access logs and billing logs for 45 days", True),
    ("retains billing logs and access logs for 45 days", True),
    ("retains access logs and deletes billing logs after 45 days", False),
    ("retains access logs and stores billing logs for 45 days", False),
])
def test_shared_retention_duration_requires_a_shared_predicate(scope, accepted):
    q = "What is the retention period for access logs?"
    row = dict(content=f"Juniper {scope}.", dense_score=.96, rerank_score=.97)
    assert EvidenceEvaluator().evaluate(q, [row])[1] is not accepted
