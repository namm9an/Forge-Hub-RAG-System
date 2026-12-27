"""Exercise the PDF worker limit with three independent upload transactions."""

import asyncio

import httpx
import pytest

from tests.backend.integration.test_ingestion_process import _committed_schema
from tests.backend.pdf_fixture import make_pdf


@pytest.mark.postgres
@pytest.mark.asyncio
async def test_busy_upload_rolls_back_and_can_retry(monkeypatch, tmp_path):
    from app import app, db, pdf_pool
    from app.auth import Principal, require_user

    gate = tmp_path / "wait.py"
    gate.write_text(
        "import os, runpy, time\n"
        "from pathlib import Path\n"
        "root = Path(__file__).parent\n"
        "(root / f'{os.getpid()}.ready').touch()\n"
        "while not (root / 'release').exists(): time.sleep(0.02)\n"
        f"runpy.run_path({str(pdf_pool.WORKER)!r}, run_name='__main__')\n"
    )
    monkeypatch.setattr(pdf_pool, "WORKER", gate)
    monkeypatch.setitem(
        app.dependency_overrides,
        require_user,
        # Session creation serializes each owner's quota in PostgreSQL.
        lambda session_id: Principal(user_id=session_id),
    )
    async with (
        _committed_schema() as (pool, _),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        monkeypatch.setattr(db, "_pool", pool)

        async def upload(name):
            data = make_pdf([f"Orchard {name} has twelve trees."])
            return await client.post(
                "/api/documents/upload",
                params={"session_id": name},
                files={"files": (name + ".pdf", data, "application/pdf")},
            )

        pending = [
            asyncio.create_task(upload(name))
            for name in ("orchard-east", "orchard-west")
        ]
        try:
            async with asyncio.timeout(15):
                while len(list(tmp_path.glob("*.ready"))) < 2:
                    await asyncio.sleep(0.05)
            busy = await asyncio.wait_for(upload("orchard-north"), 5)
            assert busy.status_code == 503
            assert busy.headers["Retry-After"] == "2"
            assert not await pool.fetchval(
                "SELECT COUNT(*) FROM sessions WHERE session_id='orchard-north'"
            )
        finally:
            (tmp_path / "release").touch()
            finished = await asyncio.gather(*pending)
        assert [response.status_code for response in finished] == [200, 200]
        assert (await upload("orchard-north")).status_code == 200
        assert (
            await pool.fetchval("SELECT COUNT(DISTINCT session_id) FROM documents") == 3
        )
