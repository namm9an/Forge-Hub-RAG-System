"""Bound the process pool to two concurrent PDFs, recycling each worker after one job."""

import json
import os
import subprocess
import sys
from pathlib import Path
from threading import BoundedSemaphore

from fastapi import HTTPException

WORKER = Path(__file__).with_name("pdf_extract.py")
TIMEOUT_SECONDS = 60
_slots = BoundedSemaphore(2)


def extract_pdf(raw, settings):
    # Keep the slot until the child exits, even if the HTTP client disconnects.
    if not _slots.acquire(blocking=False):
        raise HTTPException(503, "PDF workers are busy", headers={"Retry-After": "2"})
    try:
        # The Windows venv redirector spawns another process. A timeout must kill
        # the interpreter running MuPDF itself, not just its launcher.
        executable = sys.executable
        env = {
            key: os.environ[key]
            for key in ("SystemRoot", "TEMP", "TMP")
            if key in os.environ
        }
        if sys.platform == "win32":
            executable = sys._base_executable
            env["__PYVENV_LAUNCHER__"] = sys.executable
        command = [
            executable,
            "-I",
            str(WORKER),
            str(settings.max_pages_per_document),
            str(settings.max_extracted_chars),
            str(settings.pdf_x_tolerance),
        ]
        try:
            result = subprocess.run(
                command,
                input=raw,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=env,
                timeout=TIMEOUT_SECONDS,
                check=True,
            )
            reply = json.loads(result.stdout)
            if isinstance(reply, dict) and reply["status"] in (413, 422):
                raise HTTPException(reply["status"], reply["detail"])
            pages, count = reply
            return [(number, text) for number, text in pages], count
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(503, "PDF processing timed out") from exc
        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
            TypeError,
            KeyError,
        ) as exc:
            raise HTTPException(503, "PDF processing is unavailable") from exc
    finally:
        _slots.release()
