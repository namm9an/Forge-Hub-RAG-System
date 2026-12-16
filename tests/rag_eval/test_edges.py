"""Exercise production HTTP and ranking against a rollback-owned PostgreSQL schema.

    python -m pytest -c apps/backend/pyproject.toml -p tests.backend.conftest \
        tests/rag_eval/test_edges.py --run-postgres -q
"""
from difflib import SequenceMatcher

import httpx
import pytest

from app import app, embeddings, gating
from app.auth import verify_token
from app.chat import _perform_hybrid_retrieval, _rank_parent_candidates
from app.config import get_settings
from tests.backend.integration.test_authenticated_api import authenticated_database
from tests.rag_eval.benchmark_rag import generate_benchmark_pdf

pytestmark = [pytest.mark.postgres, pytest.mark.asyncio]
_original_get_ranker = gating.CrossEncoderReranker._get_ranker
_local_model = None

LEDGER_PAGE = "The cedar ledger retains audit entries for 42 days. Its receipt code is LEDGER-429."


@pytest.fixture
def edge_client(authenticated_database, monkeypatch):
    settings = app.dependency_overrides[get_settings]()
    global _local_model
    if _local_model is None:
        monkeypatch.setattr(embeddings, "_model", None)
        from huggingface_hub.errors import LocalEntryNotFoundError

        try:
            _local_model = embeddings.get_model(settings)
        except (OSError, LocalEntryNotFoundError) as error:
            pytest.skip(f"Cached BGE-M3 encoder required ({type(error).__name__})")
    monkeypatch.setattr(embeddings, "_model", _local_model)
    credentials, _ = authenticated_database
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test"), credentials


async def upload(client, headers, session, pages, name="cedar.pdf"):
    response = await client.post(
        "/api/documents/upload",
        params={"session_id": session},
        headers=headers,
        files={"files": (name, generate_benchmark_pdf(pages), "application/pdf")},
    )
    assert response.status_code == 200, response.text
    return response.json()["documents"][0]["document_id"]


async def search(client, headers, session, query):
    return await client.post(
        "/api/search/hybrid",
        headers=headers,
        json={"session_id": session, "query": query, "top_k": 5},
    )


@pytest.mark.parametrize(
    "query,status",
    [
        pytest.param("", 422, id="empty"),
        pytest.param("cedar", 200, id="one-word"),
        pytest.param("cedar".ljust(2000, "a"), 200, id="2000-characters"),
        pytest.param("cedar ledger mein audit entries kitne din rehti hain?", 200, id="hinglish"),
        pytest.param("सीडर खाताबही में लेखापरीक्षा प्रविष्टियाँ कितने दिन रहती हैं?", 200, id="hindi"),
        pytest.param("receipt code LEDGER-429 – §3 / (cedar) ?", 200, id="special-characters"),
        pytest.param("SELECT retention_days FROM ledger;", 200, id="sql-as-query-text"),
    ],
)
async def test_query_boundaries(edge_client, query, status):
    client, credentials = edge_client
    headers = credentials("alice")
    async with client:
        document = await upload(client, headers, "ledger", [LEDGER_PAGE])
        result = await search(client, headers, "ledger", query)
        assert result.status_code == status, result.text
        if status == 200:
            body = result.json()
            assert body["query"] == query
            assert body["total_results"] == 1
            assert body["results"][0]["document_id"] == document


async def test_delete_and_reingest(edge_client):
    client, credentials = edge_client
    headers = credentials("alice")
    async with client:
        old_id = await upload(client, headers, "ledger", [LEDGER_PAGE])
        before = await search(client, headers, "ledger", "LEDGER-429")
        assert before.status_code == 200
        old_chunk = before.json()["results"][0]["chunk_id"]
        assert (await client.delete(f"/api/documents/{old_id}", headers=headers)).status_code == 200
        empty = await search(client, headers, "ledger", "LEDGER-429")
        assert empty.status_code == 200
        assert empty.json()["results"] == []
        new_id = await upload(
            client, headers, "ledger", ["The cedar ledger retains audit entries for 63 days now."]
        )
        after = await search(client, headers, "ledger", "cedar ledger")
        assert after.status_code == 200
        rows = after.json()["results"]
        assert [row["document_id"] for row in rows] == [new_id]
        assert rows[0]["chunk_id"] != old_chunk
        assert "63 days" in rows[0]["content"] and "42 days" not in rows[0]["content"]


async def test_same_topic_keeps_tenants_separate(edge_client):
    client, credentials = edge_client
    alice, bob = credentials("alice"), credentials("bob")
    async with client:
        a_id = await upload(client, alice, "alice-ledger", [LEDGER_PAGE])
        b_id = await upload(client, bob, "bob-ledger", [LEDGER_PAGE.replace("42", "85")])
        assert (await search(client, alice, "bob-ledger", "cedar ledger")).status_code == 404
        assert (await search(client, bob, "alice-ledger", "cedar ledger")).status_code == 404
        for headers, session, doc_id in [(alice, "alice-ledger", a_id), (bob, "bob-ledger", b_id)]:
            own = await search(client, headers, session, "cedar ledger")
            assert own.status_code == 200
            assert [row["document_id"] for row in own.json()["results"]] == [doc_id]


@pytest.fixture
def neural_settings(monkeypatch, edge_client):
    """Use real cached model weights for ranking assertions."""
    settings = app.dependency_overrides[get_settings]()
    installed = gating.get_reranker(settings.reranker_model, settings.reranker_max_length)
    monkeypatch.setattr(gating.CrossEncoderReranker, "_get_ranker", _original_get_ranker)
    if installed.gate_reranker._get_ranker() is None:
        pytest.skip("Cached FlashRank required")
    return settings


async def ranked_five(query, session, settings, headers, *, expected_page=None):
    principal = verify_token(headers["Authorization"].removeprefix("Bearer "), settings)
    candidates = await _perform_hybrid_retrieval(
        query, session, 5, settings, user_id=principal.user_id,
    )
    ranker = gating.get_reranker(settings.reranker_model, settings.reranker_max_length)
    results = await _rank_parent_candidates(
        ranker, settings, query=query, candidates=candidates, top_k=5,
        session_id=session, user_id=principal.user_id,
    )
    if expected_page is not None:
        assert expected_page in {row.page_number for row in candidates}, ("retrieval", query)
        assert expected_page in {row.page_number for row in results}, ("ranking", query)
    assert ranker.backend == "bge"
    assert len(results) == 5
    return results


async def test_literal_and_paraphrased_questions_find_the_same_source(edge_client, neural_settings):
    client, credentials = edge_client
    pages = [
        "The Juniper depot replaces a lost badge for 18 credits.",
        "The Fjord shuttle departs from platform 12 every weekday.",
        "The Quartz archive retains canceled orders for 63 days.",
        "The Larch museum admits children under age nine for free.",
        "The Helix clinic accepts appointment changes until noon on Thursday.",
        "The Willow warehouse dispatches fragile cargo by rail.",
        "The Juniper depot sells bus passes at the front desk.",
        "The Fjord office replaces damaged tickets at no charge.",
    ]
    cases = [
        (1, "What is the Juniper lost badge replacement fee?", "How much does Juniper charge if I misplace my access card?"),
        (2, "Which platform does the Fjord shuttle depart from?", "Where do I board the Fjord bus on a Monday?"),
        (6, "How does Willow dispatch fragile cargo?", "What transport does Willow use to ship breakable goods?"),
    ]
    headers = credentials("alice")
    async with client:
        await upload(client, headers, "paraphrases", pages)
        for page, literal, alternative in cases:
            for query in (literal, alternative):
                await ranked_five(query, "paraphrases", neural_settings, headers, expected_page=page)


async def test_near_duplicates_do_not_take_all_five(edge_client, neural_settings):
    client, credentials = edge_client
    sentence = "The cedar ledger retains audit entries for 42 days before automatic deletion."
    copies = [f"{sentence} Publication revision {index}." for index in range(5)]
    diverse = [
        "The cedar ledger retains failed login receipts for 12 days before they are dropped.",
        "The archival ledger keeps audit entries on optics and airflow as separate records.",
        "Older cedar ledger snapshots are exported weekly and retained for three months.",
        "Cedar audit entries must identify an author and record the source workstation name.",
    ]
    async with client:
        await upload(client, credentials("alice"), "ledger", copies + diverse)
        results = await ranked_five(
            "How long does the cedar ledger retain audit entries?", "ledger", neural_settings, credentials("alice"),
        )
    near_copy_count = sum(
        SequenceMatcher(None, row.content.casefold(), copies[0].casefold()).ratio() >= 0.90
        for row in results
    )
    assert near_copy_count < 5, [(row.page_number, row.content) for row in results]


async def test_boilerplate_is_absent_from_top_five(edge_client, neural_settings):
    client, credentials = edge_client
    pages = [
        LEDGER_PAGE,
        "Audit entries in the cedar ledger expire after 42 days.",
        "A weekly cron job deletes cedar ledger audit data after the retention period.",
        "Exceptions to cedar ledger audit entry retention must be approved by operations.",
        "The cedar ledger records audit entries locally before backups run.",
        "Disclaimer: all cedar ledger documentation is provided as is and may change. All rights reserved.",
        "Internal footer. This cedar ledger handbook may not be reproduced without written consent.",
    ]
    async with client:
        await upload(client, credentials("alice"), "ledger", pages)
        results = await ranked_five(
            "How long does the cedar ledger retain audit entries?", "ledger", neural_settings, credentials("alice"),
        )
    assert any("42 days" in row.content for row in results)
    assert all(row.page_number <= 5 for row in results), [(row.page_number, row.content) for row in results]


async def test_pgvector_dedup_uses_only_owned_candidates_in_the_same_session(edge_client, authenticated_database):
    from math import sqrt
    from uuid import UUID

    from app.retrieval import _semantic_duplicate_pairs, deduplicate_ranked_candidates
    from app.schemas import SearchResultItem

    client, credentials = edge_client
    _, connection = authenticated_database
    alice = credentials("alice")
    boilerplate = "Cedar operations manual. Internal use only."
    pages = [
        f"{boilerplate} Cedar ledger retains audit entries for forty two days.",
        f"{boilerplate} An administrative archive discards old activity receipts after six weeks.",
        f"{boilerplate} A repair technician replaces the air filter after regular inspections.",
    ]
    async with client:
        owned = await upload(client, alice, "ledger", pages)
        other_session = await upload(client, alice, "archive", ["A weekday service note."])
        foreign_owner = await upload(client, credentials("bob"), "private", ["A separate maintenance memo."])

    async def chunk_ids(document_id):
        return [row["id"] for row in await connection.fetch(
            "SELECT id FROM chunks WHERE document_id=$1 ORDER BY page_number", UUID(document_id),
        )]

    a, b, c = await chunk_ids(owned)
    d, = await chunk_ids(other_session)
    e, = await chunk_ids(foreign_owner)
    settings = app.dependency_overrides[get_settings]()
    for chunk_id, overlap, axis in ((a, 1.0, 1), (b, 0.98, 1), (c, 0.96, 2), (d, 1.0, 1), (e, 1.0, 1)):
        components = [0.0] * settings.embedding_dimension
        components[0] = overlap
        components[axis] = sqrt(1 - overlap ** 2)
        await connection.execute(
            "UPDATE embeddings SET embedding=$2::vector WHERE chunk_id=$1",
            chunk_id, "[" + ",".join(str(value) for value in components) + "]",
        )

    principal = verify_token(alice["Authorization"].removeprefix("Bearer "), settings)
    pairs = await _semantic_duplicate_pairs([str(chunk) for chunk in (a, b, c, d, e)], "ledger", principal.user_id)
    assert pairs == {frozenset((str(a), str(b)))}

    ranked = [
        SearchResultItem(chunk_id=str(chunk), document_id=owned, filename="cedar.pdf",
                         page_number=index, score=1.0 / index, content=text)
        for index, (chunk, text) in enumerate(zip((a, b, c), pages, strict=True), 1)
    ]
    result = await deduplicate_ranked_candidates(ranked, top_k=2, session_id="ledger", user_id=principal.user_id)
    assert [row.chunk_id for row in result] == [str(a), str(c)]


async def test_bge_comparison_returns_only_the_two_session_documents(edge_client, neural_settings):
    from app.chat import citation_tag
    from app.schemas import Source

    client, credentials = edge_client
    headers = credentials("alice")
    async with client:
        a = await upload(client, headers, "retail", ["The return period is 14 days."], "guide.pdf")
        b = await upload(client, headers, "retail", ["The return period is 30 days."], "terms.pdf")
        await upload(client, headers, "separate", ["The return period is 90 days."], "older.pdf")
        result = await client.post("/api/chat", headers=headers, json={
            "session_id": "retail", "query": "What is the return period?",
        })
    assert result.status_code == 200, result.text
    body = result.json()
    sources = [Source(**row) for row in body["sources"]]
    assert {s.document_id for s in sources} == {a, b}
    assert body["confidence"] == "AMBIGUOUS" and not body["refusal_triggered"]
    assert all(citation_tag(s) in body["answer"] for s in sources)
    assert "14 days" in body["answer"] and "30 days" in body["answer"]
    assert "90 days" not in body["answer"]
    assert gating.get_reranker(neural_settings.reranker_model, neural_settings.reranker_max_length).backend == "bge"
