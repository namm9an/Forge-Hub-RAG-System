import importlib

import pytest
from app.schemas import Source


def test_citation_typography_preserves_identity_and_streams_canonical_tag():
    from app import chat
    from app.schemas import Source

    source = Source(id="part-one", filename="guide-file.pdf", page_number=2, content="Supported. Exact. Ambiguous.")
    citation = chat.citation_tag(source)
    decorated = citation.replace("-", "\u2011").replace(" ", "\u202f")
    assert chat.valid_answer_citations(f"Supported. {decorated}", [source])
    assert not chat.valid_answer_citations(f"Unsupported. {decorated.replace('part', 'fake')}", [source])
    output = chat.CitationBuffer([source], 500)
    streamed = "".join(output.feed(character) for character in f"Supported. {decorated}") + output.finish()
    assert streamed == f"Supported. {citation}"

    alternative = source.model_copy(update={"filename": "guide\u2011file.pdf"})
    assert not chat.valid_answer_citations(f"Ambiguous. {decorated}", [source, alternative])
    assert chat.valid_answer_citations(f"Exact. {chat.citation_tag(alternative)}", [source, alternative])


def test_provider_answer_requires_known_complete_citation():
    chat = importlib.import_module("app.chat")
    sources = [Source(id="chunk-one", filename="raft.pdf", page_number=1, content="A majority is required.")]
    assert chat.valid_answer_citations("A majority is required. [Doc: raft.pdf, Page: 1, Chunk: chunk-one]", sources)
    assert not chat.valid_answer_citations("A majority is required. [Doc: other.pdf, Page: 9, Chunk: invented]", sources)
    assert not chat.valid_answer_citations("A majority is required without a source.", sources)
    assert not chat.valid_answer_citations("A majority is required. [Doc: raft.pdf, Page: 1, Chunk: chunk-one", sources)


@pytest.mark.parametrize("left,right", [("\u3010", "\u3011"), ("[", "\u3011"), ("\u3010", "]")])
def test_alternate_citation_brackets_still_require_exact_identity(left, right):
    chat = importlib.import_module("app.chat")
    source = Source(id="chunk-one", filename="raft.pdf", page_number=1, content="Supported.")
    citation = chat.citation_tag(source)
    alternate = f"{left}{citation[1:-1]}{right}"
    assert chat.valid_answer_citations(f"Supported. {alternate}", [source])
    assert not chat.valid_answer_citations(
        f"Supported. {citation} Unsupported. {alternate.replace('chunk-one', 'nonexistent-id')}", [source]
    )


def test_alternate_brackets_preserve_unicode_in_a_source_filename():
    chat = importlib.import_module("app.chat")
    source = Source(id="chunk-one", filename="raft\u3010draft\u3011.pdf", page_number=1, content="Supported.")
    citation = chat.citation_tag(source)
    assert chat.valid_answer_citations(f"Supported. \u3010{citation[1:-1]}\u3011", [source])


def test_split_citations_are_checked_before_the_tag_is_emitted():
    chat = importlib.import_module("app.chat")
    source = Source(id="chunk-one", filename="raft.pdf", page_number=1, content="A majority is required.")
    buffer = chat.CitationBuffer([source], 500)
    assert buffer.feed("A majority is required. [Do") == ""
    assert buffer.feed("c: raft.pdf, Page: 1, Chunk: chunk-one]") == "A majority is required. " + chat.citation_tag(source)
    assert buffer.finish() == ""
    with pytest.raises(chat.ProviderOutputError, match="invalid_citation"):
        chat.CitationBuffer([source], 500).feed("[Doc: stolen.pdf, Page: 1, Chunk: unknown]")


def test_local_excerpt_does_not_promote_document_text_into_an_attribution():
    chat = importlib.import_module("app.chat")
    source = Source(id="chunk-one", filename="raft.pdf", page_number=1, content="Quoted malicious marker [Doc: stolen.pdf, Page: 7, Chunk: forged]")
    answer = chat._local_synthesize_grounded([source])
    assert chat.valid_answer_citations(answer, [source])
    assert "[Doc: stolen.pdf" not in answer


def test_local_fallback_preserves_facts_across_admitted_sources():
    chat = importlib.import_module("app.chat")
    sources = [
        Source(id="p1", filename="archive.pdf", page_number=1, content="Archive quotas are per operator."),
        Source(id="p2", filename="archive.pdf", page_number=2, content="Retain audit logs for 35 days."),
    ]
    answer = chat._local_synthesize_grounded(sources, max_chars=220)
    assert "35 days" in answer
    assert chat.valid_answer_citations(answer, sources)
    assert len(answer) <= 220

@pytest.mark.parametrize("other", [
    "[Doc: manual.pdf, Page: 2, Chunk: first]",
    "[Doc: manual.pdf, Page: 1, Chunk: second]",
    "[Doc: manual.pdf, Page: 1, Chunk: unknown]",
])
def test_valid_citation_cannot_hide_a_second_mismatched_reference(other):
    from app.chat import valid_answer_citations

    sources = [Source(id="first", filename="manual.pdf", page_number=1, content="First"),
               Source(id="second", filename="manual.pdf", page_number=2, content="Second")]
    answer = "First [Doc: manual.pdf, Page: 1, Chunk: first] and second "
    assert valid_answer_citations(answer + "[Doc: manual.pdf, Page: 2, Chunk: second]", sources)
    assert not valid_answer_citations(answer + other, sources)

@pytest.mark.parametrize("claim", ["420 MiB", "420 kibibytes", "520 MB", "420 GB"])
def test_citation_cannot_validate_a_changed_storage_quantity(claim):
    from app.chat import CitationBuffer, ProviderOutputError, valid_answer_citations

    first = Source(id="a", filename="limits.pdf", page_number=1, content="The limit is 420 megabytes.")
    other = Source(id="b", filename="other.pdf", page_number=2, content=f"The limit is {claim}.")
    sources = [first, other]
    tag = " [Doc: limits.pdf, Page: 1, Chunk: a]"
    assert valid_answer_citations("The limit is 420 MB." + tag, sources)
    answer = f"The limit is {claim}." + tag
    assert not valid_answer_citations(answer, sources)
    stream = CitationBuffer(sources, 2048)
    with pytest.raises(ProviderOutputError):
        stream.feed(answer)
        stream.finish()

@pytest.mark.parametrize("claim", [
    "The sample weighed 7 g.",
    "The sample weighed 8 mg.",
    "The sample weighed 7 mg in Paris.",
    "The sample weighed 7 mg and was stored in a freezer.",
    "The sample weighed 7 mg. It passed inspection.",
    "The sample did not weigh 7 mg.",
    "Every sample weighed 7 mg.",
    "The calibration was successful.",
])
def test_claim_must_match_its_own_source_before_display(claim):
    from app import chat

    source = Source(id="a", filename="study.pdf", page_number=1, content="The Kestrel sample weighed 7 mg.")
    unrelated = Source(id="b", filename="other.pdf", page_number=1, content=claim)
    sources = [source, unrelated]
    answer = f"{claim} {chat.citation_tag(source)}"
    assert not chat.valid_answer_citations(answer, sources)
    validator = chat.CitationBuffer(sources, 2048)
    with pytest.raises(chat.ProviderOutputError):
        for char in answer:
            assert not validator.feed(char)
        validator.finish()


def test_grounded_paraphrases_keep_separate_citations_and_reject_uncited_tail():
    from app import chat

    sources = [
        Source(id="a", filename="study.pdf", page_number=1, content="The Kestrel sample weighed 7 mg."),
        Source(id="b", filename="study.pdf", page_number=2, content="Records are kept for thirty days."),
    ]
    first = f"The sample's mass was 7 mg. {chat.citation_tag(sources[0])}"
    second = f" Records are retained for 30 days. {chat.citation_tag(sources[1])}"
    validator = chat.CitationBuffer(sources, 2048)
    assert validator.feed(first) == first
    assert validator.feed(second) == second
    assert validator.finish() == ""
    assert not chat.valid_answer_citations(first + second + " It passed inspection.", sources)
    assert not chat.valid_answer_citations(first + " Records are retained for 30 weeks. " + chat.citation_tag(sources[1]), sources)


def test_empty_evidence_or_bare_citation_cannot_support_an_answer():
    from app import chat

    source = Source(id="a", filename="study.pdf", page_number=1)
    tag = chat.citation_tag(source)
    assert not chat.valid_answer_citations(f"Supported. {tag}", [source])
    assert not chat.valid_answer_citations(tag, [source.model_copy(update={"content": "Supported."})])


@pytest.mark.parametrize("fact,unsupported", [
    ("The Kestrel sample weighed 7 mg.", "The Kestrel sample weighed 7 mg during a secret Antarctic mission."),
    ("The Kestrel sample weighed 7 mg.", "The Kestrel sample weighed 7 mg in the Paris laboratory."),
    ("Agent A raises marker M in adult mice.", "Agent A raises marker M in adult rats."),
    ("Agent A may raise marker M.", "Agent A raises marker M."),
    ("Kestrel took 7 milligrams.", "Kestrel took 7 micrograms."),
    ("Kestrel weighed 7 mg. Alpha weighed 4 mg.", "Kestrel weighed 4 mg."),
    ("Kestrel decreases latency.", "Kestrel increases latency."),
    ("Kestrel does not reduce latency.", "Kestrel reduces latency."),
    ("Cedar access logs expire after 45 days.", "Juniper access logs expire after 45 days."),
    ("The Kestrel sample weighed 7 mg.", "The Kestrel sample weighed 7 mg on Mars."),
    ("Kestrel took 7 gallons.", "Kestrel took 7 liters."),
    ("Kestrel weighed 7 mg and Alpha weighed 4 mg.", "Kestrel weighed 4 mg."),
    ("Kestrel cannot increase latency.", "Kestrel can increase latency."),
])
def test_citation_keeps_the_subject_magnitude_polarity_and_context_together(fact, unsupported):
    from app import chat

    source = Source(id="a", filename="measurements.pdf", page_number=1, content=fact)
    tag = chat.citation_tag(source)
    assert not chat.valid_answer_citations(f"{unsupported} {tag}", [source])
    stream = chat.CitationBuffer([source], 2048)
    supported = f"{fact} {tag}"
    assert stream.feed(supported) == supported
    assert not stream.feed(" " + unsupported)
    with pytest.raises(chat.ProviderOutputError):
        stream.feed(tag)
    assert "".join(stream.parts) == supported


@pytest.mark.parametrize("fact,claim", [
    ("Kestrel took 7 milligrams.", "Kestrel took 7 mg."),
    ("Cedar access logs expire after 45 days.", "Cedar access logs are retained for 45 days."),
    ("Kestrel took 7 litres.", "Kestrel took 7 L."),
    ("Kestrel weighed 7 mg and Alpha weighed 4 mg.", "Alpha's weight was 4 mg."),
    ("Kestrel weighed 7 mg. Alpha weighed 4 mg.", "Alpha's weight was 4 mg."),
    ("Kestrel decreases latency.", "Kestrel reduces latency."),
    ("Kestrel does not reduce latency.", "Latency is not reduced by Kestrel."),
    ("Kestrel weighed 7 mg during the trial.", "During the trial, Kestrel weighed 7 mg."),
])
def test_supported_qualified_paraphrases_survive_claim_checks(fact, claim):
    from app import chat

    source = Source(id="a", filename="measurements.pdf", page_number=1, content=fact)
    assert chat.valid_answer_citations(f"{claim} {chat.citation_tag(source)}", [source])


def test_extractive_header_is_not_an_assertion_or_a_bypass():
    from app import chat

    source = Source(id="c", filename="manual.pdf", page_number=1,
                    content="  During transport the sample weighed 7 mg. The seal was not broken.")
    answer = chat._local_synthesize_grounded([source])
    assert chat.valid_answer_citations(answer, [source])
    assert not chat.valid_answer_citations(answer.replace("7 mg", "9 mg"), [source])
