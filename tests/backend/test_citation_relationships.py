import pytest
from app.schemas import Source


@pytest.mark.parametrize("evidence,claim", [
    ("The board approved the proposal.", "The board rejected the proposal."),
    ("Ada hired Ben.", "Ben hired Ada."),
    ("Ada hired Ben.", "Ada was hired by Ben."),
    ("The buyer paid the supplier.", "The supplier paid the buyer."),
    ("The company acquired Atlas.", "The company sold Atlas."),
    ("Atlas rejected the offer. Cedar accepted it.", "Atlas accepted the offer."),
    ("North funded South.", "South funded North."),
    ("The gate opened.", "The gate closed."),
])
def test_reversed_or_changed_relation_is_never_emitted(evidence, claim):
    from app import chat

    source = Source(id="a", filename="record.pdf", content=evidence)
    tag = chat.citation_tag(source)
    answer = f"{claim} {tag}"
    assert not chat.valid_answer_citations(answer, [source])
    stream = chat.CitationBuffer([source], 2048)
    assert stream.feed(answer[:-1]) == ""
    with pytest.raises(chat.ProviderOutputError, match="unsupported_claim"):
        stream.feed(answer[-1])
    assert not stream.parts


@pytest.mark.parametrize("evidence,claim", [
    ("Ada hired Ben.", "Ben was hired by Ada."),
    ("The contract was signed by Ana.", "Ana signed the contract."),
    ("The board approved the proposal yesterday.", "The board approved the proposal."),
    ("North reduced latency.", "North decreased latency."),
])
def test_supported_relationship_survives_rephrasing(evidence, claim):
    from app import chat

    source = Source(id="a", filename="record.pdf", content=evidence)
    answer = f"{claim} {chat.citation_tag(source)}"
    assert chat.valid_answer_citations(answer, [source])
    stream = chat.CitationBuffer([source], 2048)
    assert stream.feed(answer) + stream.finish() == answer


@pytest.mark.parametrize("evidence,claim,other", [
    ("Ada rejected the proposal after Ben approved the proposal.", "Ada approved the proposal.", "Ben approved the proposal."),
    ("North hired Eli before South hired Tim.", "North hired Tim.", "North hired Eli."),
    ("The reader returned Atlas because the editor requested Nova.", "The reader requested Nova.", "The editor requested Nova."),
])
def test_citation_cannot_join_arguments_across_clauses(evidence, claim, other):
    from app import chat

    source = Source(id="a", filename="record.pdf", content=evidence)
    tag = chat.citation_tag(source)
    assert chat.valid_answer_citations(f"{other} {tag}", [source])
    assert not chat.valid_answer_citations(f"{claim} {tag}", [source])
    stream = chat.CitationBuffer([source], 2048)
    with pytest.raises(chat.ProviderOutputError, match="unsupported_claim"):
        stream.feed(f"{claim} {tag}")
    assert not stream.parts


def test_table_citations_preserve_the_row_and_column_of_each_value():
    from app import chat

    source = Source(id="a", filename="schedule.pdf", content=(
        "Environment | Recovery Window | Retention\n"
        "Staging | 15 minutes | 7 days\nProduction | 8 hours | 90 days"
    ))
    tag = chat.citation_tag(source)
    for claim, supported in [
        ("Staging recovery window is 15 minutes.", True),
        ("Production retention is 90 days.", True),
        ("Staging recovery window is 8 hours.", False),
        ("Production retention is 8 hours.", False),
    ]:
        answer = f"{claim} {tag}"
        assert chat.valid_answer_citations(answer, [source]) is supported
        stream = chat.CitationBuffer([source], 2048)
        if supported:
            assert stream.feed(answer) + stream.finish() == answer
        else:
            with pytest.raises(chat.ProviderOutputError):
                stream.feed(answer)
