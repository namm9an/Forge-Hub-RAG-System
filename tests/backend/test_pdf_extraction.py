"""Fallback parsing must retain the primary parser's limits and source pages."""

import pytest

from tests.backend.pdf_fixture import make_pdf


@pytest.mark.parametrize("primary", ["failure", "empty"])
def test_secondary_reader_preserves_original_page_numbers(monkeypatch, primary):
    from app import pdf_extract

    def open_primary(**kwargs):
        if primary == "failure":
            raise RuntimeError("primary unavailable")
        return pdf_extract.pymupdf.Document()

    monkeypatch.setattr(pdf_extract.pymupdf, "open", open_primary)
    pages, count = pdf_extract.extract_pdf(make_pdf(["", "Page two"]), 2, 100, 1.5)
    assert count == 2
    assert [(number, text.strip()) for number, text in pages] == [(2, "Page two")]


@pytest.mark.parametrize("limit", ["pages", "characters"])
def test_secondary_reader_enforces_resource_limits(monkeypatch, limit):
    from app import pdf_extract

    monkeypatch.setattr(
        pdf_extract.pymupdf, "open", lambda **kwargs: pdf_extract.pymupdf.Document()
    )
    max_pages, max_chars = (1, 100) if limit == "pages" else (2, 10)
    with pytest.raises(pdf_extract.PDFError) as exc:
        pdf_extract.extract_pdf(
            make_pdf(["abcdef", "ghijkl"]), max_pages, max_chars, 1.5
        )
    assert exc.value.args[0] == 413


def test_prose_crossing_a_table_edge_survives_once():
    import pymupdf
    from app.pdf_extract import extract_pdf

    with pymupdf.open() as document:
        page = document.new_page()
        for x in (100, 200, 300):
            page.draw_line((x, 100), (x, 180))
        for y in (100, 140, 180):
            page.draw_line((100, y), (300, y))
        page.insert_text((70, 125), "Note AlphaValue", fontname="cour", fontsize=10)
        page.insert_text((210, 125), "Beta")
        page.insert_text((110, 165), "Gamma")
        page.insert_text((210, 165), "Delta")
        pages, _ = extract_pdf(document.tobytes(), 1, 500, 1.5)
    text = pages[0][1]
    assert text.count("Note") == text.count("AlphaValue") == 1
    assert "AlphaValue | Beta" in text
    assert "Gamma | Delta" in text
