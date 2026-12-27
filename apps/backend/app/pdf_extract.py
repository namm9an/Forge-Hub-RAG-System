"""Single-document worker. Only this process opens the native PDF parser."""

import contextlib
import io
import json
import math
import sys

import pymupdf
from pypdf import PdfReader


class PDFError(Exception):
    """A document rejection safe to return to the caller."""


def _ruled_tables(page):
    edges = sum(len(drawing["items"]) for drawing in page.get_drawings())
    if not 2 <= edges <= 256:
        return
    for table in page.find_tables(strategy="lines_strict").tables:
        box = pymupdf.Rect(table.bbox)
        area = sum(pymupdf.Rect(cell).get_area() for cell in table.cells if cell)
        # A partial grid can enclose unrelated prose. Keep its original text.
        if (
            table.row_count >= 2
            and table.col_count >= 2
            and math.isclose(area, box.get_area(), rel_tol=1e-5)
        ):
            yield box, table.extract()


def _table_rows(rows):
    for row in rows:
        cells = [" ".join((cell or "").split()) for cell in row]
        while cells and not cells[-1]:
            cells.pop()
        if cells:
            yield " | ".join(cells)


def _page_text(page, tolerance):
    tables = list(_ruled_tables(page))
    emitted = set()
    lines = []
    flags = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    for block in page.get_text("rawdict", flags=flags)["blocks"]:
        for line in block.get("lines", []):
            chars = []
            for span in line["spans"]:
                for char in span["chars"]:
                    left, top, right, bottom = char["bbox"]
                    if (
                        char["c"] == " "
                        and char.get("synthetic")
                        and right - left <= tolerance
                    ):
                        continue
                    for index, (box, rows) in enumerate(tables):
                        if ((left + right) / 2, (top + bottom) / 2) in box:
                            if chars:
                                lines.append("".join(chars))
                                chars.clear()
                            if index not in emitted:
                                lines.extend(_table_rows(rows))
                                emitted.add(index)
                            break
                    else:
                        chars.append(char["c"])
            if chars:
                lines.append("".join(chars))
    return "\n".join(lines)


def extract_pdf(raw, max_pages, max_chars, x_tolerance):
    def collect(pages, read):
        count = len(pages)
        if count > max_pages:
            raise PDFError(413, "PDF page limit exceeded")
        results = []
        total = 0
        for number, page in enumerate(pages, 1):
            text = (read(page) or "").replace("\x00", " ")
            total += len(text)
            if total > max_chars:
                raise PDFError(413, "PDF extracted text limit exceeded")
            if text.strip():
                results.append((number, text))
        return results, count

    try:
        with pymupdf.open(stream=raw, filetype="pdf") as doc:
            if doc.needs_pass or not doc.is_pdf:
                raise PDFError(422, "Corrupt or unreadable PDF")
            result = collect(doc, lambda page: _page_text(page, x_tolerance))
            if result[0]:
                return result
    except PDFError:
        raise
    except (RuntimeError, ValueError, OSError, pymupdf.mupdf.FzErrorBase):
        pass  # Retry with the independent reader under the same resource limits.
    try:
        reader = PdfReader(io.BytesIO(raw))
        if getattr(reader, "is_encrypted", False):
            raise PDFError(422, "Corrupt or unreadable PDF")
        result = collect(reader.pages, lambda page: page.extract_text())
    except PDFError:
        raise
    except Exception as exc:
        raise PDFError(422, "Corrupt or unreadable PDF") from exc
    if not result[0]:
        raise PDFError(422, "PDF contains no extractable text")
    return result


if __name__ == "__main__":
    # Reserve stdout for the reply. Native layout diagnostics must not corrupt it.
    with contextlib.redirect_stdout(sys.stderr):
        try:
            reply = extract_pdf(
                sys.stdin.buffer.read(),
                int(sys.argv[1]),
                int(sys.argv[2]),
                float(sys.argv[3]),
            )
        except PDFError as error:
            reply = {"status": error.args[0], "detail": error.args[1]}
    sys.stdout.buffer.write(json.dumps(reply, ensure_ascii=False).encode("utf-8"))
