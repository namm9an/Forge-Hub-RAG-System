"""Process boundaries and recovery for PDF uploads."""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from app.config import Settings
from fastapi import HTTPException

from tests.backend.pdf_fixture import make_pdf


def worker(tmp_path, monkeypatch, body):
    from app import pdf_pool

    script = tmp_path / "fixture.py"
    script.write_text(body, encoding="utf-8")
    monkeypatch.setattr(pdf_pool, "WORKER", script)
    return pdf_pool


@pytest.mark.parametrize("fault", ["crash", "timeout"])
def test_failed_child_is_reaped_and_next_upload_succeeds(tmp_path, monkeypatch, fault):
    settings = Settings(_env_file=None)
    raw = make_pdf(["The next upload succeeds."])
    with monkeypatch.context() as isolated:
        pool = worker(
            tmp_path,
            isolated,
            """
import os, sys, time
from pathlib import Path
Path(__file__).with_suffix('.started').write_text(str(os.getpid()))
"""
            + ("os._exit(7)" if fault == "crash" else "time.sleep(30)"),
        )
        isolated.setattr(pool, "TIMEOUT_SECONDS", 5)
        started = time.monotonic()
        with pytest.raises(HTTPException) as error:
            pool.extract_pdf(raw, settings)
        assert pool.WORKER.with_suffix(".started").is_file()
        assert error.value.status_code == 503
        assert time.monotonic() - started < 20
    assert "next upload" in pool.extract_pdf(raw, settings)[0][0][1]


def test_two_isolated_workers_reject_excess_and_keep_results_separate(
    tmp_path, monkeypatch
):
    pool = worker(
        tmp_path,
        monkeypatch,
        """
import json, os, sys, time
from pathlib import Path
folder = Path(__file__).parent
name = sys.stdin.buffer.read().decode()
(folder / name).write_text(str(os.getpid()))
while not (folder / 'release').exists():
    time.sleep(.01)
print(json.dumps([[[1, name]], 1]))
""",
    )
    settings = Settings(_env_file=None)
    names = ["left", "right"]
    with ThreadPoolExecutor(2) as threads:
        jobs = [
            threads.submit(pool.extract_pdf, name.encode(), settings) for name in names
        ]
        try:
            deadline = time.monotonic() + 15
            while any(not (tmp_path / name).exists() for name in names):
                assert time.monotonic() < deadline
                time.sleep(0.01)
            pids = {int((tmp_path / name).read_text()) for name in names}
            assert len(pids) == 2 and os.getpid() not in pids
            with pytest.raises(HTTPException) as error:
                pool.extract_pdf(b"excess", settings)
            assert error.value.status_code == 503 and not (tmp_path / "excess").exists()
        finally:
            (tmp_path / "release").touch()
        assert [job.result() for job in jobs] == [([(1, name)], 1) for name in names]


def test_parser_process_does_not_inherit_application_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-only")
    pool = worker(
        tmp_path,
        monkeypatch,
        """
import json, os, sys
assert sys.flags.isolated and 'GROQ_API_KEY' not in os.environ
assert not any(name in sys.modules for name in ('app', 'torch', 'transformers'))
print(json.dumps([[[1, 'isolated']], 1]))
""",
    )
    assert pool.extract_pdf(b"input", Settings(_env_file=None)) == (
        [(1, "isolated")],
        1,
    )


def test_supervisor_controls_the_interpreter_that_actually_parses(
    tmp_path, monkeypatch
):
    import subprocess

    pool = worker(
        tmp_path,
        monkeypatch,
        """
import os, json
print(json.dumps([[[1, str(os.getpid())]], 1]))
""",
    )
    children = []
    launch = subprocess.Popen

    def capture(*args, **kwargs):
        process = launch(*args, **kwargs)
        children.append(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", capture)
    pages, _ = pool.extract_pdf(b"input", Settings(_env_file=None))
    assert len(children) == 1
    assert int(pages[0][1]) == children[0].pid
    assert children[0].poll() == 0
