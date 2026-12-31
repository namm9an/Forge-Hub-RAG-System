"""Stable continuation under timestamp ties, concurrent changes and private sessions."""

import httpx
import pytest

from app import app

pytestmark = [pytest.mark.postgres, pytest.mark.asyncio]


@pytest.mark.parametrize(("path", "field", "table"), [
    ("/api/documents", "documents", "documents"),
    ("/api/chat/history", "messages", "chat_history"),
    ("/api/sessions/history", "messages", "chat_history"),
])
async def test_private_pages_survive_deleted_boundary(authenticated_database, path, field, table):
    credentials, connection = authenticated_database
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test", headers=credentials("reader"),
    ) as client:
        async def create():
            return (await client.post("/api/sessions")).json()["session_id"]

        sid = await create()
        if table == "documents":
            sql = "INSERT INTO documents(session_id,filename,file_size) SELECT $1,'same.pdf',10"
        else:
            sql = ("INSERT INTO chat_history(session_id,user_message,assistant_message,processing_time_ms) "
                   "SELECT $1,'same','reply',1")
        rows = await connection.fetch(sql + " FROM generate_series(1,5) RETURNING id", sid)
        ids = sorted((str(row["id"]) for row in rows), reverse=True)
        params = {"session_id": sid, "limit": 2}
        first = (await client.get(path, params=params)).json()
        assert [r["id"] for r in first[field]] == ids[:2]
        after = {**params, "cursor": first["next_cursor"]}
        assert (await client.get(path, params=after, headers=credentials("other"))).status_code == 404
        assert (await client.get(path, params={**after, "session_id": await create()})).status_code == 422
        assert (await client.get(path, params={**after, "cursor": "broken"})).status_code == 422
        await connection.execute(f"DELETE FROM {table} WHERE id=$1", ids[1])
        second = (await client.get(path, params=after)).json()
        assert [r["id"] for r in second[field]] == ids[2:4]
        assert (await client.get(path, params=after)).json() == second
        last = (await client.get(path, params={**params, "cursor": second["next_cursor"]})).json()
        assert [r["id"] for r in last[field]] == ids[4:]
        assert last.get("next_cursor") is None
        await connection.execute(f"UPDATE {table} SET created_at=NULL WHERE session_id=$1", sid)
        legacy = (await client.get(path, params=params)).json()
        assert [r["id"] for r in legacy[field]] == [ids[0], ids[2]]
        tail = (await client.get(path, params={**params, "cursor": legacy["next_cursor"]})).json()
        assert [r["id"] for r in tail[field]] == ids[3:]
        assert tail.get("next_cursor") is None
