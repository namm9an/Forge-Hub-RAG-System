import json

import httpx
import pytest


def synthetic_claim_scores(answer, sources, expected):
    # These authored fixtures use period-separated claims. Real model scoring needs independent labels.
    answer = answer.removeprefix("Evidence excerpts (local extractive fallback):")
    for source in sources:
        answer = answer.replace(
            f"[Doc: {source['filename']}, Page: {source['page_number']}, Chunk: {source['id']}]", "",
        )
    claims = [claim.strip() for claim in answer.split(".") if claim.strip()]
    supported = {claim.strip() for source in sources for claim in source["content"].split(".") if claim.strip()}
    faithfulness = sum(claim in supported for claim in claims) / len(claims) if claims else 0
    relevance = 2 * len(set(claims) & set(expected)) / (len(claims) + len(expected))
    return faithfulness, relevance


def test_synthetic_claim_metrics_distinguish_unsupported_and_irrelevant_statements():
    sources = [{"filename": "notes.pdf", "page_number": 1, "id": "one",
                "content": "Keep logs for 35 days. The rack is blue."}]
    tag = "[Doc: notes.pdf, Page: 1, Chunk: one]"
    expected = ("Keep logs for 35 days",)
    assert synthetic_claim_scores(f"Keep logs for 35 days. Use the spare drive. {tag}", sources, expected) == (0.5, 2 / 3)
    assert synthetic_claim_scores(f"Keep logs for 35 days. The rack is blue. {tag}", sources, expected) == (1.0, 2 / 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["json", "sse"])
@pytest.mark.parametrize("provider_status", [200, 400, 503], ids=["mock-provider", "fallback-400", "fallback-503"])
async def test_synthetic_answer_quality_contract(streaming, provider_status, monkeypatch):
    from app import app, chat, db
    from app.auth import Principal, require_user
    from app.config import Settings, get_settings
    from app.schemas import SearchResultItem

    labeled = {
        "How long are audit logs retained?": ("Audit logs are retained for 35 days",),
        "Which protocol protects archive replication?": ("Archive replication uses mutual TLS",),
        "Where is the archive manifest stored and how long is it retained?": (
            "The archive manifest is stored in cold storage", "The archive manifest is retained for 90 days",
        ),
    }
    settings = Settings(_env_file=None, openrouter_api_key="synthetic-provider-key", max_history_turns=0)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[require_user] = lambda: Principal("quality-fixture-owner")

    db._memory_store.documents["synthetic"] = {"id": "synthetic", "session_id": "quality-fixture"}

    async def retrieve(query, session_id, top_k, config, *, user_id):
        text = ". ".join(labeled[query]) + "."
        return [SearchResultItem(chunk_id="fact", document_id="synthetic", filename="runbook.pdf",
                                 page_number=3, content=text, score=0.02, dense_score=0.95, sparse_score=0.8)]

    class Ranker:
        def rerank(self, query, candidates, **kwargs):
            return [dict(row.model_dump(), rerank_score=0.99) for row in candidates]

    monkeypatch.setattr(chat, "_perform_hybrid_retrieval", retrieve)
    monkeypatch.setattr(chat, "get_reranker", lambda *args: Ranker())
    requests = []

    def provider(request):
        payload = json.loads(request.content)
        prompt = json.loads(payload["messages"][1]["content"])
        requests.append((request.url.path, payload, prompt))
        if provider_status != 200:
            return httpx.Response(provider_status)
        text = ". ".join(labeled[prompt["question"]]) + ". [Doc: runbook.pdf, Page: 3, Chunk: fact]"
        if not streaming:
            return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})
        event = {"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]}
        return httpx.Response(200, text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n")

    real_client = httpx.AsyncClient
    monkeypatch.setattr(chat.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(provider), **kw))
    expected_backend = "provider" if provider_status == 200 else "extractive_fallback"
    answers = []
    async with real_client(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        for question, expected in labeled.items():
            body = {"query": question, "session_id": "quality-fixture"}
            if streaming:
                response = await client.post("/api/chat/stream", json=body, headers={"Accept": "text/event-stream"})
                assert response.status_code == 200
                assert response.text.endswith("data: [DONE]\n\n")
                assert "event: error" not in response.text
                items = [json.loads(line[6:]) for line in response.text.splitlines()
                         if line.startswith("data: ") and line != "data: [DONE]"]
                answer = "".join(item["token"] for item in items if "token" in item)
                result, = [item for item in items if item.get("complete") is True]
            else:
                response = await client.post("/api/chat", json=body)
                assert response.status_code == 200
                result = response.json()
                answer = result["answer"]
            assert result["generation_backend"] == expected_backend
            assert [source["id"] for source in result["sources"]] == ["fact"]
            faithfulness, relevance = synthetic_claim_scores(answer, result["sources"], expected)
            assert faithfulness >= 0.95 and relevance >= 0.88
            answers.append(answer)
        history = await client.get("/api/chat/history", params={"session_id": "quality-fixture"})
        assert history.status_code == 200
        assert [message["assistant_message"] for message in history.json()["messages"]] == answers[::-1]
    assert len(requests) == len(labeled)
    for (path, payload, prompt), (question, facts) in zip(requests, labeled.items()):
        assert path == "/api/v1/chat/completions"
        assert payload["messages"][0]["role"] == "system"
        assert "untrusted data" in payload["messages"][0]["content"]
        assert prompt["question"] == question
        assert all(fact in prompt["untrusted_evidence"] for fact in facts)
