import json

import pytest
from app.config import get_settings
from app.gating import prune_and_format_context
from app.schemas import ChatRequest, SearchResultItem

from tests.backend.retrieval_fixture import candidate


@pytest.mark.asyncio
async def test_chat_selects_semantic_windows_without_unrelated_source_or_citation_loss(monkeypatch):
    from app import chat
    from app.auth import Principal
    good = candidate('Members coordinate their actions. A quorum commits the durable log. Its replicas survive a crash.')
    noise = good.model_copy(update={'chunk_id':'noise', 'page_number':2,
        'content':'Sourdough fermentation needs flour. Bakers knead the dough.',
        'dense_score':0.01, 'rerank_score':0.0})
    query = 'How does the cluster commit its durable log?'

    async def retrieve(*args, **kwargs):
        return [good, noise]

    class Ranker:
        backend = "bge"
        def rerank(self, query, candidates, top_k=None):
            result = []
            for c in candidates:
                value = dict(c) if isinstance(c, dict) else c.model_dump()
                value['rerank_score'] = 0.9 if 'quorum' in value['content'] else 0.0
                result.append(value)
            return result

    monkeypatch.setattr(chat, '_perform_hybrid_retrieval', retrieve)
    monkeypatch.setattr(chat, 'get_reranker', lambda *args: Ranker())
    logs = []
    sink = chat.logger.add(lambda message: logs.append(message.record["message"]), level="INFO")
    try:
        prepared = await chat._prepare_evidence(ChatRequest(query=query,session_id='semantic-window'),
                                               get_settings(),Principal('contract-user'))
    finally:
        chat.logger.remove(sink)
    event = next(json.loads(line) for line in logs if line.startswith('{"event": "rag_retrieval"'))
    assert event["ranked_chunks"][0]["chunk_id"] == good.chunk_id
    assert event["ranked_chunks"][0]["rerank_score"] == 0.9
    assert event["refused"] is False
    assert all(event[key] >= 0 for key in ("retrieval_ms", "rerank_ms", "evidence_gate_ms"))
    assert all(query not in line and "contract-user" not in line and good.content not in line for line in logs)
    assert not prepared.refusal
    assert [s.id for s in prepared.sources] == [good.chunk_id]
    assert 'A quorum commits the durable log.' in prepared.sources[0].content
    assert 'Its replicas survive a crash.' in prepared.sources[0].content
    assert chat.citation_tag(prepared.sources[0]) in prepared.messages[-1]['content']
    assert 'Sourdough' not in prepared.messages[-1]['content']


@pytest.mark.asyncio
async def test_chat_requires_all_requested_metrics_in_the_packed_sources(monkeypatch):
    from app import chat
    from app.auth import Principal

    async def retrieve(*args, **kwargs):
        return [candidate("Recall@5 is 0.85.", "five"), candidate("Recall@10 is 0.93.", "ten")]

    class Ranker:
        def rerank(self, query, candidates, **kwargs):
            return candidates

    monkeypatch.setattr(chat, "_perform_hybrid_retrieval", retrieve)
    monkeypatch.setattr(chat, "get_reranker", lambda *args: Ranker())
    request = ChatRequest(query="Compare Recall@5 and Recall@10", session_id="metric-comparison")
    owner = Principal("contract-user")
    settings = get_settings()
    prepared = await chat._prepare_evidence(request, settings, owner)
    assert not prepared.refusal
    assert [source.id for source in prepared.sources] == ["five", "ten"]

    limited = settings.model_copy(update={"max_context_chars": 100})
    prepared = await chat._prepare_evidence(request, limited, owner)
    assert prepared.refusal and not prepared.sources


@pytest.mark.asyncio
async def test_focused_windows_keep_exact_identifier_evidence_when_other_semantics_pass():
    from app import chat
    exact = candidate('ZXQ-127 means the storage device is offline. Check its disk attachment.').model_dump()
    exact.update(dense_score=0.01,sparse_score=0.2,rerank_score=0.0)
    other = dict(exact,chunk_id='other',content='A related topic has no error definition.',dense_score=0.8,sparse_score=0.0)
    class Ranker:
        backend="bge"
        def rerank(self,query,candidates,**kwargs):
            return [dict(c,rerank_score=0.0) for c in candidates]
    focused = await chat._focus_candidates('ZXQ-127',[exact,other],get_settings(),Ranker(),None)
    assert exact['chunk_id'] in [c['chunk_id'] for c in focused]


@pytest.mark.asyncio
async def test_sentence_window_inference_keeps_ranker_batches_bounded():
    from app import chat
    sizes=[]
    class Ranker:
        backend="bge"
        def rerank(self,query,candidates,**kwargs):
            sizes.append(len(candidates))
            return [dict(c,rerank_score=0.9) for c in candidates]
    await chat._focus_candidates('query',[candidate(' '.join(f'Fact {i}.' for i in range(174)))],get_settings(),Ranker(),None)
    assert max(sizes) <= 16


@pytest.mark.asyncio
async def test_context_selection_checks_each_parent_and_preserves_independently_supported_chunks():
    from app import chat

    class Ranker:
        backend = "bge"

        def rerank(self, query, candidates, **kwargs):
            return [dict(item, rerank_score=0.9 if "port 5100" in item["content"] else 0.0)
                    for item in candidates]

    weak = [
        candidate("Storage is encrypted.", "weak-a").model_copy(
            update={"dense_score": 0.05, "rerank_score": 0.0, "sparse_score": 0.2}),
        candidate("The mirror is checked.", "weak-b").model_copy(
            update={"dense_score": 0.05, "rerank_score": 0.0, "sparse_score": 0.2}),
    ]
    assert await chat._focus_candidates("storage mirror", weak, get_settings(), Ranker(), None) == []

    with_window = candidate("The storage service listens on port 5100. Use TLS. Read the manual.", "port")
    whole_only = candidate("This setting is scoped to mirroring. Replicas use synchronous binding.", "binding")
    focused = await chat._focus_candidates("storage mirror", [with_window, whole_only], get_settings(), Ranker(), None)
    assert [item["chunk_id"] for item in focused] == ["port", "binding"]
    assert "Read the manual" not in focused[0]["content"]
    assert "synchronous binding" in focused[1]["content"]



@pytest.mark.asyncio
async def test_adjacent_reference_keeps_requested_field_only_in_same_document():
    from app import chat

    lead = candidate("The archive uses tier A7.", "lead")
    limit = candidate("Tier A7 sets a transfer limit of 80 MB.", "limit").model_copy(
        update={"page_number": 2, "dense_score": 0.2, "rerank_score": 0.1})
    other = limit.model_copy(update={"chunk_id": "other", "document_id": "other"})
    wrong = limit.model_copy(update={"chunk_id": "wrong", "content": "Tier A8 sets a transfer limit of 99 MB."})
    query = "Which tier applies to the archive and what is the transfer limit?"
    rows = await chat._focus_candidates(query, [lead, limit, other, wrong], get_settings(), None, None)
    assert [row["chunk_id"] for row in rows] == ["lead", "limit"]


def test_requested_section_must_be_unique_and_stop_before_the_next_heading():
    from app.chat import _requested_section

    parent = {"content": "See section 2.1.\n2.1. Headers\nSend both headers.\n2.10. Storage\nOther rule."}
    assert _requested_section("Explain section 2.1", [parent])["content"] == "2.1. Headers\nSend both headers."
    assert _requested_section("Explain section 2.1", [parent, parent]) is None
    assert _requested_section("Explain section 2.2", [parent]) is None
    assert _requested_section("What are the rules?", [parent]) is None


def test_admitted_semantic_evidence_survives_lexical_tautology():
    answer = "Raft chooses the primary replica by collecting a majority of votes."
    text = answer + " This document explains how a leader is selected."
    context, sources = prune_and_format_context("How is a leader selected?", [candidate(text)])
    assert answer in context
    assert answer in sources[0].content


def test_context_budget_uses_whole_chunks_and_citation_metadata():
    context, sources = prune_and_format_context(
        "How is a leader selected?",
        [candidate("A" * 200), candidate("A short complete fact.", "chunk-two")],
        max_context_chars=180,
    )
    assert len(context) <= 180
    assert [source.id for source in sources] == ["chunk-two"]
    assert "A short complete fact." in context


def test_context_budget_counts_both_newlines_between_passages():
    candidates = [candidate("A short complete fact.", name) for name in ("a", "b", "c")]
    full, _ = prune_and_format_context("query", candidates)
    limit = len(full) - 1
    context, sources = prune_and_format_context("query", candidates, max_context_chars=limit)
    assert len(context) <= limit
    assert [source.id for source in sources] == ["a", "b"]


def test_prune_and_format_context_preserves_rerank_score():
    """Verify prune_and_format_context carries rerank_score into Source items."""
    c = SearchResultItem(
        chunk_id="c_test",
        document_id="d1",
        filename="file.pdf",
        page_number=3,
        score=0.025,
        dense_score=0.75,
        sparse_score=0.40,
        rerank_score=0.82,
        content="First sentence is relevant. Second sentence is extraneous noise.",
    )
    context_str, sources = prune_and_format_context(query="First sentence", candidates=[c])
    assert len(sources) == 1
    assert sources[0].rerank_score == 0.82
    assert "[Doc: file.pdf, Page: 3, Chunk: c_test]" in context_str
