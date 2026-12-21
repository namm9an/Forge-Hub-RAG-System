import importlib

import pytest
from app.schemas import Source


def test_citation_typography_preserves_identity_and_streams_canonical_tag():
    from app import chat
    from app.schemas import Source

    source = Source(id="part-one", filename="guide-file.pdf", page_number=2)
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
    source = Source(id="chunk-one", filename="raft.pdf", page_number=1)
    citation = chat.citation_tag(source)
    alternate = f"{left}{citation[1:-1]}{right}"
    assert chat.valid_answer_citations(f"Supported. {alternate}", [source])
    assert not chat.valid_answer_citations(
        f"Supported. {citation} Unsupported. {alternate.replace('chunk-one', 'nonexistent-id')}", [source]
    )


def test_alternate_brackets_preserve_unicode_in_a_source_filename():
    chat = importlib.import_module("app.chat")
    source = Source(id="chunk-one", filename="raft\u3010draft\u3011.pdf", page_number=1)
    citation = chat.citation_tag(source)
    assert chat.valid_answer_citations(f"Supported. \u3010{citation[1:-1]}\u3011", [source])


def test_split_citations_are_checked_before_the_tag_is_emitted():
    chat = importlib.import_module("app.chat")
    source = Source(id="chunk-one", filename="raft.pdf", page_number=1, content="A majority is required.")
    buffer = chat.CitationBuffer([source], 500)
    assert buffer.feed("A majority is required. [Do") == "A majority is required. "
    assert buffer.feed("c: raft.pdf, Page: 1, Chunk: chunk-one]") == chat.citation_tag(source)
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

    sources = [Source(id="first", filename="manual.pdf", page_number=1),
               Source(id="second", filename="manual.pdf", page_number=2)]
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
