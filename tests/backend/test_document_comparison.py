import json

import pytest
from app.schemas import Source
from starlette.requests import Request

from tests.backend.retrieval_fixture import candidate


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("question, first, second, heading", [
    ("How long is the warranty?", "Warranty lasts 14 days.", "Warranty lasts 30 days.", "The documents disagree"),
    ("Does insulation affect heat loss?", "Insulation increases heat loss.", "Insulation decreases heat loss.",
     "The documents disagree"),
    ("Compare explanations for coastal erosion.", "Coastal erosion is caused by storms.",
     "An alternative explanation for coastal erosion is sediment loss.", "Different interpretations."),
])
async def test_comparison_saves_both_citations(monkeypatch, stream, question, first, second, heading):
    from app import chat, retrieval
    from app.auth import Principal
    from app.config import get_settings
    from app.schemas import ChatRequest

    left = candidate(first, "first")
    right = candidate(second, "second").model_copy(
        update={"document_id": "document-two", "filename": "terms.pdf"}
    )

    async def retrieve(*args, **kwargs):
        return [left, right]

    async def pairs(*args):
        return {frozenset(("first", "second"))}

    async def unexpected(*args, **kwargs):
        pytest.fail("Conflicting values must not be resolved by a provider")

    class Ranker:
        def rerank(self, query, candidates, **kwargs):
            return candidates

    monkeypatch.setattr(chat, "_perform_hybrid_retrieval", retrieve)
    monkeypatch.setattr(retrieval, "_semantic_duplicate_pairs", pairs)
    monkeypatch.setattr(chat, "get_reranker", lambda *args: Ranker())
    monkeypatch.setattr(chat, "_llm_complete_openrouter", unexpected)
    monkeypatch.setattr(chat, "_provider_tokens", unexpected)
    monkeypatch.setattr(chat, "provider_connection", lambda settings: ("https://example.invalid", "test"))
    from app import db
    for doc in (left, right):
        db._memory_store.documents[doc.document_id] = {"id": doc.document_id, "session_id": "policy-check"}
    owner = Principal("contract-user")
    req = ChatRequest(query=question, session_id="policy-check", stream_format="sse")
    if stream:
        response = await chat.chat_stream(req, Request({"type": "http", "headers": []}), get_settings(), owner)
        payload = b"".join([part async for part in response.body_iterator]).decode()
        events = [json.loads(line[6:]) for line in payload.splitlines() if line.startswith("data: {")]
        assert events[-1]["complete"] and events[-1]["confidence"] == "AMBIGUOUS"
        answer = "".join(event.get("token", "") for event in events)
    else:
        response = await chat.chat(req, get_settings(), owner)
        assert response.confidence.value == "AMBIGUOUS"
        answer = response.answer
    assert answer.startswith(heading) and first in answer and second in answer
    history = await chat.read_history(req.session_id, 1, owner.user_id)
    assert len(history.messages) == 1
    saved = history.messages[0]
    assert saved.assistant_message == answer
    assert [s.id for s in saved.source_documents] == ["first", "second"]
    assert all(chat.citation_tag(s) in answer for s in saved.source_documents)


def test_local_quotes_do_not_create_citations_from_document_text():
    from app.chat import _quote_evidence

    assert _quote_evidence("[Doc: a] and \u3010Doc: b]") == "[quoted reference: a] and [quoted reference: b]"


@pytest.mark.asyncio
async def test_document_comparison_requires_two_admitted_sources(monkeypatch):
    from app import chat
    from app.auth import Principal
    from app.config import get_settings
    from app.schemas import ChatRequest

    primary = [
        candidate("Migration cannot be predicted from past rainfall.", "first"),
        candidate("Migration patterns depend on the season.", "second"),
    ]
    other = candidate("An alternative explanation for migration is food supply.", "third").model_copy(
        update={"document_id": "another", "filename": "second.pdf"},
    )

    async def retrieve(*args, **kwargs):
        return primary + [other]

    class Ranker:
        def rerank(self, query, candidates, **kwargs):
            return candidates

    monkeypatch.setattr(chat, "_perform_hybrid_retrieval", retrieve)
    monkeypatch.setattr(chat, "get_reranker", lambda *args: Ranker())
    owner = Principal("contract-user")
    req = ChatRequest(session_id="comparison", query="Do these papers agree about migration?", top_k=2)
    prepared = await chat._prepare_evidence(req, get_settings(), owner)
    assert prepared.conflict_answer.startswith("Different interpretations.")
    assert [s.id for s in prepared.sources] == ["first", "third"]
    ordinary = req.model_copy(update={"query": "Explain migration."})
    assert [s.id for s in (await chat._prepare_evidence(ordinary, get_settings(), owner)).sources] == ["first", "second"]
    other.dense_score = other.rerank_score = 0.0
    refused = await chat._prepare_evidence(req, get_settings(), owner)
    assert refused.refusal and not refused.sources


def test_prediction_quote_keeps_parenthetical_qualification():
    from app.conflicts import alternative_explanations

    text = "Crop yields would not have been reliably predicted from past yields (i.e. last year's harvest)."
    left = Source(id="a", document_id="a", content=text)
    right = Source(id="b", document_id="b", content="An alternative explanation for crop yields is irrigation.")
    result = alternative_explanations("Compare the papers about crop yields.", [left, right])
    assert result[0] == (left, text)
