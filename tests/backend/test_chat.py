import asyncio
import importlib
import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest
import pytest_asyncio
from app import app
from app.config import get_settings
from app.db import _memory_store, execute, fetchval
from app.schemas import ChatRequest, ConfidenceLevel, Source
from httpx import ASGITransport, AsyncClient
from starlette.requests import Request

from tests.backend.retrieval_fixture import candidate


@pytest_asyncio.fixture
async def stream_setup(monkeypatch):
    from app import app
    from app.auth import Principal, require_user
    from app.config import Settings
    from app.sessions import authorize_session

    chat = importlib.import_module("app.chat")
    principal = Principal(user_id="rag-test-owner")
    settings = Settings(_env_file=None, openrouter_api_key="synthetic-provider-key")
    app.dependency_overrides[require_user] = lambda: principal
    app.dependency_overrides[get_settings] = lambda: settings
    record_id = await authorize_session("rag-stream-session", principal.user_id, create=True)
    _memory_store.documents["document-one"] = {"id": "document-one", "session_id": "rag-stream-session"}
    source = Source(id="chunk-one", document_id="document-one", filename="raft.pdf", page_number=1, content="A majority is required.")

    async def prepare(*args, **kwargs):
        return chat.PreparedEvidence(record_id, perf_counter(), 1, "Raft majority", ConfidenceLevel.HIGH, False, [source], [])

    monkeypatch.setattr(chat, "_prepare_evidence", prepare)
    return chat, settings, principal, app


async def stream_request(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.post("/api/chat/stream", headers={"Accept": "text/event-stream"}, json={
            "query": "Explain Raft majority voting.", "session_id": "rag-stream-session",
        })


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_chat_delivers_canonical_citation_from_fragmented_alternate_marker(stream_setup, monkeypatch, stream):
    from app.config import Settings

    chat, _, _, app = stream_setup
    settings = Settings(llm_provider="groq", groq_api_key="synthetic-key")
    app.dependency_overrides[get_settings] = lambda: settings
    tag = "[Doc: raft.pdf, Page: 1, Chunk: chunk-one]"

    async def provider(*args):
        for token in ("A majority is required. \u3010D", "oc: raft.pdf, Page: 1, Chunk: chunk-one", "\u3011"):
            yield token

    monkeypatch.setattr(chat, "_provider_tokens", provider)
    if stream:
        response = await stream_request(app)
        assert '"generation_backend": "provider"' in response.text
        assert tag in response.text
        assert 'event: error' not in response.text
    else:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/chat", json={"query": "Explain Raft", "session_id": "rag-stream-session"})
        assert response.status_code == 200
        assert response.json()["answer"] == f"A majority is required. {tag}"


@pytest.mark.asyncio
async def test_provider_error_before_output_uses_fallback_and_saves_completed_history(stream_setup, monkeypatch):
    from app import db
    chat, _, _, app = stream_setup

    async def unavailable(*args):
        raise chat.ProviderOutputError("provider_http_error")
        yield "unreachable"

    monkeypatch.setattr(chat, "_provider_tokens", unavailable)
    response = await stream_request(app)
    assert response.status_code == 200
    assert "extractive_fallback" in response.text
    assert "event: complete" in response.text
    assert "data: [DONE]" in response.text
    assert "event: error" not in response.text
    assert len(db._memory_store.chat_history) == 1
    assert db._memory_store.chat_history[0]["assistant_message"].endswith("[Doc: raft.pdf, Page: 1, Chunk: chunk-one]")


@pytest.mark.asyncio
async def test_partial_provider_failure_does_not_splice_fallback_or_save_history(stream_setup, monkeypatch):
    from app import db
    chat, _, _, app = stream_setup

    async def interrupted(*args):
        yield "An incomplete provider answer. "
        raise RuntimeError("synthetic-private-provider-payload")

    monkeypatch.setattr(chat, "_provider_tokens", interrupted)
    response = await stream_request(app)
    assert "event: error" in response.text
    assert '"complete": false' in response.text
    assert "event: complete" not in response.text
    assert "extractive fallback" not in response.text
    assert "synthetic-private-provider-payload" not in response.text
    assert response.text.endswith("data: [DONE]\n\n")
    assert not db._memory_store.chat_history


@pytest.mark.asyncio
@pytest.mark.parametrize(("finish_reason", "late_token"), [
    ("stop", None), (None, None), ("length", None), ("content_filter", None),
    ("stop", "Unexpected content after stop."),
])
async def test_provider_done_marker_requires_explicit_completion(stream_setup, monkeypatch, finish_reason, late_token):
    import httpx
    from app import db
    chat, _, _, app = stream_setup
    original_client = httpx.AsyncClient
    fragment = "A majority is required. [Doc: raft.pdf, Page: 1, Chunk: chunk-one]"
    events = [{"choices": [{"finish_reason": None, "delta": {"content": fragment}}]}]
    if finish_reason is not None:
        events.append({"choices": [{"finish_reason": finish_reason, "delta": {}}]})
    if late_token is not None:
        events.append({"choices": [{"finish_reason": None, "delta": {"content": late_token}}]})
    payload = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"

    def client_factory(**kwargs):
        kwargs["transport"] = httpx.MockTransport(lambda request: httpx.Response(200, text=payload))
        return original_client(**kwargs)

    monkeypatch.setattr(chat.httpx, "AsyncClient", client_factory)
    response = await stream_request(app)
    assert fragment in response.text
    if finish_reason == "stop" and late_token is None:
        assert "event: complete" in response.text
        assert db._memory_store.chat_history[0]["assistant_message"] == fragment
    else:
        assert "event: error" in response.text
        assert "event: complete" not in response.text
        assert "Unexpected content after stop." not in response.text
        assert not db._memory_store.chat_history


@pytest.mark.asyncio
async def test_valid_provider_stream_preserves_incremental_content_and_stores_once(stream_setup, monkeypatch):
    from app import db
    chat, _, _, app = stream_setup

    async def completed(*args):
        for text in ("A majority is required. ", "[Do", "c: raft.pdf, Page: 1, Chunk: chunk-one]"):
            yield text

    monkeypatch.setattr(chat, "_provider_tokens", completed)
    response = await stream_request(app)
    assert "event: complete" in response.text
    assert '"generation_backend": "provider"' in response.text
    assert "event: error" not in response.text
    assert len(db._memory_store.chat_history) == 1
    assert db._memory_store.chat_history[0]["assistant_message"] == "A majority is required. [Doc: raft.pdf, Page: 1, Chunk: chunk-one]"


@pytest.mark.asyncio
async def test_answer_without_citation_is_not_stored_as_complete(stream_setup, monkeypatch):
    from app import db
    chat, _, _, app = stream_setup

    async def unsupported(*args):
        yield "An unsupported statement with no citation."

    monkeypatch.setattr(chat, "_provider_tokens", unsupported)
    response = await stream_request(app)
    assert "event: error" in response.text
    assert "event: complete" not in response.text
    assert not db._memory_store.chat_history


@pytest.mark.asyncio
async def test_cancelling_stream_closes_provider_and_keeps_history_incomplete(stream_setup, monkeypatch):
    from app import db
    chat, settings, principal, _ = stream_setup
    closed = []

    async def running(*args):
        try:
            yield "A majority is required. [Doc: raft.pdf, Page: 1, Chunk: chunk-one]"
            await asyncio.sleep(60)
        finally:
            closed.append(True)

    monkeypatch.setattr(chat, "_provider_tokens", running)
    response = await chat.chat_stream(
        importlib.import_module("app.schemas").ChatRequest(query="Explain Raft.", session_id="rag-stream-session"),
        Request({"type": "http", "headers": [(b"accept", b"text/event-stream")], "query_string": b""}),
        settings=settings, principal=principal,
    )
    stream = response.body_iterator
    assert b"event: metadata" in await stream.__anext__()
    assert b"A majority is required." in await stream.__anext__()
    await stream.aclose()
    assert closed == [True]
    assert not db._memory_store.chat_history


@pytest.mark.asyncio
async def test_persistence_failure_is_not_reported_as_completed(stream_setup, monkeypatch):
    chat, settings, _, app = stream_setup
    settings.openrouter_api_key = None

    async def fail_save(*args):
        raise RuntimeError("synthetic-private-database-payload")

    monkeypatch.setattr(chat, "_save_completed_turn", fail_save)
    response = await stream_request(app)
    assert "history_persistence_failed" in response.text
    assert "event: complete" not in response.text
    assert "synthetic-private-database-payload" not in response.text


@pytest.mark.asyncio
async def test_chat_endpoints_require_authentication_before_retrieval(stream_setup):
    from app.auth import require_user
    _, _, _, app = stream_setup
    app.dependency_overrides.pop(require_user)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        for endpoint in ("/api/chat", "/api/chat/stream"):
            response = await client.post(endpoint, json={"query": "Explain Raft.", "session_id": "rag-stream-session"})
            assert response.status_code == 401


@pytest.mark.asyncio
async def test_owned_history_cannot_be_read_by_another_principal(stream_setup):
    from app.auth import Principal
    chat, _, _, _ = stream_setup
    with pytest.raises(importlib.import_module("fastapi").HTTPException) as failure:
        await chat.get_history(session_id="rag-stream-session", limit=10, principal=Principal(user_id="other-owner"))
    assert failure.value.status_code == 404


@pytest.mark.asyncio
async def test_actual_chat_pipeline_uses_owner_history_for_followup(monkeypatch):
    from app import db
    from app.auth import Principal
    from app.config import Settings
    from app.sessions import authorize_session

    chat = importlib.import_module("app.chat")
    owner = Principal(user_id="history-owner")
    settings = Settings(_env_file=None)
    await authorize_session("followup-session", owner.user_id, create=True)
    _memory_store.documents["document-one"] = {"id": "document-one", "session_id": "followup-session"}
    await db.execute(
        "INSERT INTO chat_history (session_id,user_message,assistant_message,source_documents,processing_time_ms) VALUES ($1,$2,$3,$4::jsonb,$5)",
        "followup-session", "How does Raft elect its leader?", "Do not use this assistant text as a fact.", "[]", 1,
    )
    calls = []

    async def retrieve(query, session_id, top_k, config, *, user_id):
        calls.append((query, session_id, user_id))
        return [candidate("Raft requires a majority of votes to elect a leader.")]

    monkeypatch.setattr(chat, "_perform_hybrid_retrieval", retrieve)
    result = await chat.chat(
        ChatRequest(query="What happens when it splits votes?", session_id="followup-session"),
        settings=settings, principal=owner,
    )
    assert "Raft" in calls[0][0]
    assert "assistant text" not in calls[0][0]
    assert calls[0][1:] == ("followup-session", "history-owner")
    assert result.generation_backend == "extractive_fallback"
    assert result.retrieval_query == calls[0][0]
    assert db._memory_store.chat_history[-1]["user_message"] == "What happens when it splits votes?"


@pytest.mark.asyncio
async def test_search_rejects_another_users_session_before_embedding(stream_setup):
    from app.sessions import authorize_session
    _, _, _, app = stream_setup
    await authorize_session("other-session", "another-owner", create=True)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/search/hybrid", json={"query": "secret", "session_id": "other-session"})
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_get_search_invalid_query_is_a_validation_error_not_server_failure(stream_setup):
    _, _, _, app = stream_setup
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        for query in ("   ", "x" * 4001):
            response = await client.get("/api/search/hybrid", params={"q": query, "session_id": "rag-stream-session"})
            assert response.status_code == 422


@pytest.mark.asyncio
async def test_provider_json_response_is_bounded_before_parsing(monkeypatch):
    import httpx
    chat = importlib.import_module("app.chat")
    original_client = httpx.AsyncClient

    def client_factory(**kwargs):
        return original_client(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"a" * 40000)), **kwargs)

    monkeypatch.setattr(chat.httpx, "AsyncClient", client_factory)
    with pytest.raises(chat.ProviderOutputError, match="provider_response_limit"):
        await chat._llm_complete_openrouter("synthetic", [], "synthetic-model", max_answer_chars=100)


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["stop", "length", "content_filter", "tool_calls", None, "unknown"])
async def test_nonstream_history_only_accepts_completed_provider_answers(stream_setup, monkeypatch, finish_reason):
    import httpx
    from app import db
    chat, _, _, app = stream_setup
    original_client = httpx.AsyncClient
    fragment = "A majority is required. [Doc: raft.pdf, Page: 1, Chunk: chunk-one]"

    def client_factory(**kwargs):
        if "transport" not in kwargs:
            kwargs["transport"] = httpx.MockTransport(lambda request: httpx.Response(200, json={
                "choices": [{"finish_reason": finish_reason, "message": {"content": fragment}}],
            }))
        return original_client(**kwargs)

    monkeypatch.setattr(chat.httpx, "AsyncClient", client_factory)
    async with original_client(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/chat", json={"query": "Explain Raft", "session_id": "rag-stream-session"})
    assert response.status_code == 200
    result = response.json()
    if finish_reason == "stop":
        assert result["generation_backend"] == "provider"
        assert result["answer"] == fragment
    else:
        assert result["generation_backend"] == "extractive_fallback"
        assert result["answer"].startswith("Evidence excerpts")
    assert len(db._memory_store.chat_history) == 1
    assert db._memory_store.chat_history[0]["assistant_message"] == result["answer"]


@pytest.mark.asyncio
async def test_provider_sse_line_is_bounded_even_without_a_newline():
    chat = importlib.import_module("app.chat")

    class Response:
        async def aiter_bytes(self):
            yield b"data: " + b"a" * 18000

    settings = SimpleNamespace(max_answer_chars=100)
    with pytest.raises(chat.ProviderOutputError, match="provider_event_limit"):
        async for _ in chat._provider_payloads(Response(), settings, perf_counter() + 5):
            pass


@pytest.mark.asyncio
async def test_provider_sse_decoder_handles_fragmented_utf8_and_requires_completion(monkeypatch):
    import httpx
    chat = importlib.import_module("app.chat")
    original_client = httpx.AsyncClient
    event = {"choices": [{"delta": {"content": "majorité"}, "finish_reason": "stop"}]}
    payload = ("data: " + json.dumps(event, ensure_ascii=False) + "\n\ndata: [DONE]\n\n").encode()

    class Bytes(httpx.AsyncByteStream):
        async def __aiter__(self):
            for value in payload:
                yield bytes([value])

    def client_factory(**kwargs):
        return original_client(transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=Bytes())), **kwargs)

    monkeypatch.setattr(chat.httpx, "AsyncClient", client_factory)
    settings = SimpleNamespace(provider_timeout_seconds=5, max_answer_chars=100, llm_model="synthetic", openrouter_api_key="synthetic")
    assert [token async for token in chat._provider_tokens(settings, [])] == ["majorité"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_ollama_uses_loopback_without_keys_and_turns_thinking_off(stream_setup, monkeypatch, stream):
    import httpx
    from app.config import Settings

    chat, _, _, app = stream_setup
    settings = Settings(llm_provider="ollama", llm_model="forge-qwen",
                        openrouter_api_key="unused-cloud-key", gemini_api_key="unused-google-key")
    app.dependency_overrides[get_settings] = lambda: settings
    original_client = httpx.AsyncClient
    requests = []
    answer = "A majority is required. [Doc: raft.pdf, Page: 1, Chunk: chunk-one]"

    def provider(request):
        requests.append(request)
        if stream:
            event = {"choices": [{"delta": {"content": answer}, "finish_reason": "stop"}]}
            return httpx.Response(200, text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]})

    monkeypatch.setattr(chat.httpx, "AsyncClient", lambda **kwargs: original_client(
        transport=httpx.MockTransport(provider), **kwargs,
    ))
    if stream:
        response = await stream_request(app)
        assert '"generation_backend": "provider"' in response.text
        assert answer in response.text
    else:
        async with original_client(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/chat", json={"query": "Explain Raft", "session_id": "rag-stream-session"})
        assert response.json()["generation_backend"] == "provider"
        assert response.json()["answer"] == answer
    assert len(requests) == 1
    request = requests[0]
    assert str(request.url) == "http://127.0.0.1:11434/v1/chat/completions"
    assert "authorization" not in request.headers
    payload = json.loads(request.content)
    assert payload["model"] == "forge-qwen"
    assert payload["reasoning_effort"] == "none"
    assert (payload.get("stream") is True) == stream


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("primary,fallback,expected", [
    (200, 200, ["groq"]),
    (429, 200, ["groq", "gemini"]),
    (503, 200, ["groq", "gemini"]),
    ("timeout", 200, ["groq", "gemini"]),
    (400, 200, ["groq"]),
    (503, 503, ["groq", "gemini"]),
    ("partial", 200, ["groq"]),
    ("unconfigured", 200, []),
])
async def test_groq_uses_only_gemini_failover(stream_setup, monkeypatch, stream, primary, fallback, expected):
    import httpx
    from app import db
    from app.config import Settings

    chat, _, _, app = stream_setup
    cfg = Settings(
        llm_provider="groq", groq_api_key=None if primary == "unconfigured" else "synthetic-groq-key",
        gemini_api_key="synthetic-gemini-key", openrouter_api_key="must-stay-private",
        provider_timeout_seconds=1,
    )
    app.dependency_overrides[get_settings] = lambda: cfg
    original_client = httpx.AsyncClient
    seen = []
    cited = "[Doc: raft.pdf, Page: 1, Chunk: chunk-one]"

    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"Partial Groq answer"}}]}\n\n'
            raise httpx.ReadError("synthetic private upstream response")

    async def provider(request):
        name = "groq" if request.url.host == "api.groq.com" else "gemini"
        seen.append(name)
        body = json.loads(request.content)
        if name == "groq":
            assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
            assert request.headers["authorization"] == "Bearer synthetic-groq-key"
            assert body["model"] == "openai/gpt-oss-120b"
            assert body["reasoning_effort"] == "low" and body["include_reasoning"] is False
            status = primary
        else:
            assert str(request.url) == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
            assert request.headers["authorization"] == "Bearer synthetic-gemini-key"
            assert body["model"] == "gemini-3.5-flash-lite"
            status = fallback
        if status == "timeout":
            await asyncio.sleep(5)
            raise AssertionError("Primary exhausted its time budget")
        if status == "partial":
            return httpx.Response(200, stream=BrokenStream())
        if status != 200:
            return httpx.Response(status, text="synthetic private upstream response")
        answer = f"{name} says a majority is required. {cited}"
        event = {"choices": [{"delta": {"content": answer}, "finish_reason": "stop"}]}
        return httpx.Response(200, text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n")

    monkeypatch.setattr(chat.httpx, "AsyncClient", lambda **kwargs: original_client(
        transport=httpx.MockTransport(provider), **kwargs,
    ))
    if stream:
        response = await stream_request(app)
    else:
        async with original_client(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/chat", json={"query": "Explain Raft", "session_id": "rag-stream-session"})

    assert seen == expected
    succeeded = primary == 200 or primary in {429, 503, "timeout"} and fallback == 200
    if succeeded:
        assert response.status_code == 200
        assert f"{expected[-1]} says a majority is required. {cited}" in response.text
        if stream:
            assert "event: complete" in response.text
        assert len(db._memory_store.chat_history) == 1
    else:
        assert response.status_code == (200 if stream else 503)
        if stream:
            assert "event: error" in response.text and "event: complete" not in response.text
        assert not db._memory_store.chat_history
        assert "extractive_fallback" not in response.text
        assert "synthetic private upstream response" not in response.text


@pytest.mark.asyncio
async def test_chat_stream_sse_and_chunked_formats(contract_user):
    _memory_store.reset()
    sid = "stream_format_session"
    await execute("INSERT INTO SESSIONS (session_id, user_id) VALUES ($1, $2)", sid, "contract-user")

    doc_id = await fetchval(
        "INSERT INTO DOCUMENTS (session_id, filename, file_size, total_pages) VALUES ($1, $2, $3, $4) RETURNING id",
        sid, "stream.pdf", 100, 1
    )
    chunk_id = await fetchval(
        "INSERT INTO CHUNKS (document_id, chunk_index, content, content_hash, page_number, token_count) VALUES ($1, $2, $3, $4, $5, $6) RETURNING id",
        doc_id, 0, "Streaming responses support SSE protocol and raw text chunks.", "hash_stream", 1, 10
    )
    emb = np.ones(1024, dtype=np.float32) / np.sqrt(1024)
    await execute("INSERT INTO EMBEDDINGS (chunk_id, embedding, model_version) VALUES ($1, $2, $3)", chunk_id, emb, "test")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        # Case 1: Default / Raw text chunked transfer (Accept: */*)
        resp_chunked = await ac.post(
            "/api/chat/stream",
            json={"query": "Streaming responses", "session_id": sid, "threshold": 0.10},
        )
        assert resp_chunked.status_code == 200
        assert "text/plain" in resp_chunked.headers.get("content-type", "")
        assert resp_chunked.headers.get("x-accel-buffering") == "no"
        assert "Streaming responses" in resp_chunked.text

        # Case 2: Explicit SSE (Accept: text/event-stream)
        resp_sse = await ac.post(
            "/api/chat/stream",
            headers={"Accept": "text/event-stream"},
            json={"query": "Streaming responses", "session_id": sid, "threshold": 0.10},
        )
        assert resp_sse.status_code == 200
        assert "text/event-stream" in resp_sse.headers.get("content-type", "")
        assert resp_sse.headers.get("x-accel-buffering") == "no"
        assert "data: " in resp_sse.text
        assert "data: [DONE]" in resp_sse.text

@pytest.mark.parametrize("status,expected_calls", [(502, 2), (503, 2), (504, 2), (429, 1), (401, 1)])
async def test_groq_retries_only_temporary_gateway_errors_before_output(monkeypatch, status, expected_calls):
    from app import chat
    from app.config import Settings

    calls = []
    async def provider(settings, messages, url, key, model, deadline):
        calls.append(deadline)
        if len(calls) == 1:
            raise chat.ProviderHTTPError(status)
        yield "recovered"

    monkeypatch.setattr(chat, "_stream_provider_tokens", provider)
    cfg = Settings(llm_provider="groq", groq_api_key="synthetic")
    if expected_calls == 2:
        assert [token async for token in chat._provider_tokens(cfg, [])] == ["recovered"]
        assert calls[0] == calls[1]
    else:
        with pytest.raises(chat.ProviderHTTPError):
            _ = [token async for token in chat._provider_tokens(cfg, [])]
    assert len(calls) == expected_calls


async def test_transient_failure_after_first_token_is_never_retried(monkeypatch):
    from app import chat
    from app.config import Settings

    calls = []
    async def provider(*args):
        calls.append(True)
        yield "partial"
        raise chat.ProviderHTTPError(503)

    monkeypatch.setattr(chat, "_stream_provider_tokens", provider)
    cfg = Settings(llm_provider="groq", groq_api_key="synthetic")
    tokens = chat._provider_tokens(cfg, [])
    assert await anext(tokens) == "partial"
    with pytest.raises(chat.ProviderHTTPError):
        await anext(tokens)
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("claim,supported", [
    ("The sample's mass was 7 mg.", True),
    ("The sample weighed 7 mg in Paris.", False),
    ("The sample weighed 7 g.", False),
    ("The sample weighed 8 mg.", False),
    ("The sample weighed 7 mg and passed inspection.", False),
    ("The calibration succeeded.", False),
])
async def test_provider_claim_is_checked_before_display_and_history(stream_setup, monkeypatch, stream, claim, supported):
    from app import db
    from app.config import Settings

    chat, _, _, app = stream_setup
    app.dependency_overrides[get_settings] = lambda: Settings(llm_provider="groq", groq_api_key="synthetic-key")
    prepared = await chat._prepare_evidence()
    source = prepared.sources[0]
    source.content = "The Kestrel sample weighed 7 mg."
    tag = chat.citation_tag(source)

    async def provider(*args):
        yield claim
        yield " " + tag

    monkeypatch.setattr(chat, "_provider_tokens", provider)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/chat/stream" if stream else "/api/chat",
                                     headers={"Accept": "text/event-stream"} if stream else {},
                                     json={"query": "What was the mass?", "session_id": "rag-stream-session"})
    if supported:
        assert response.status_code == 200 and "provider" in response.text
        assert claim in response.text and tag in response.text
        assert db._memory_store.chat_history[0]["assistant_message"] == f"{claim} {tag}"
    else:
        if stream:
            assert "event: error" in response.text and "event: complete" not in response.text
        else:
            assert response.status_code == 503
        assert claim not in response.text
        assert not db._memory_store.chat_history
