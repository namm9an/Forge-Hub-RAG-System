"""Small text PDFs for exercising the production parser in tests."""
from io import BytesIO
from textwrap import wrap

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def make_pdf(pages: list[str]) -> bytes:
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
        lines = [f"<{line.encode('latin1').hex()}> Tj T*" for line in wrap(text, 75)]
        stream = DecodedStreamObject()
        stream.set_data(("BT /F1 10 Tf 50 720 Td 14 TL " + " ".join(lines) + " ET").encode("ascii"))
        page.replace_contents(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()
