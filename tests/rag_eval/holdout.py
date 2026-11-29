"""Load a frozen, independently written retrieval holdout on three public PDFs."""

import hashlib
import io
import json
import re
import tempfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from pypdf import PdfReader, PdfWriter

from corpus import COMMON, normalize, prepare_corpus


HERE = Path(__file__).resolve().parent
HOLDOUT = HERE / "holdout.jsonl"
LABELS = HERE / "holdout_labels.json"
SOURCES = {
    "gnu-sed.pdf": {
        "url": "https://www.gnu.org/software/sed/manual/sed.pdf",
        "upstream_sha256": "43e801b9965514fe48e5e5eb4c3aa077c376eae5e595238c90ea2ccd3867ab72",
        "pages": (5, 43),
        "excerpt_sha256": "ce4f9cf4ee2bc4e48dcb69c614c3d2f59de87d49aeba6d58325cb7a00dac070e",
    },
    "rfc9111.pdf": {
        "url": "https://www.rfc-editor.org/rfc/rfc9111.pdf",
        "upstream_sha256": "2663227a94ec8a81892a02f5697fc15c578571cdee96407adb5c60a60236c76f",
        "pages": (5, 28),
        "excerpt_sha256": "31aa52b97fd5bc6dd24fa80b40ea2e9336d816775e3af647e991a793066a8ab0",
    },
    "nist-sp330-2019.pdf": {
        "url": "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.330-2019.pdf",
        "upstream_sha256": "57fadf9d4d086bd167634afc02ed9cb71278d16a676f36bc89f7148cbe64bf78",
        "pages": (27, 40),
        "excerpt_sha256": "c678b83831bf405cbf9380cd2ef55ad2f4f08a5bd86932f5ca4fe715a8ea6894",
    },
}
COUNTS = {
    "paraphrase": 20, "keyword-heavy": 10, "section-title-dependent": 10,
    "table": 5, "multi-paragraph": 5, "unanswerable": 10,
}
FUNCTION_WORDS = COMMON | set(
    "an and are as at be but by can did do for had has how if in is it may no nor not of on "
    "or our out so the to too up us use was we yet you".split()
)


def meaningful_terms(text):
    return {token for token in re.findall(r"[a-z][a-z0-9_]+|\b\d+\b", text.casefold())
            if token not in FUNCTION_WORDS}


def _save_pdf(path, payload, digest):
    if not payload.startswith(b"%PDF-") or hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"Unexpected PDF digest or format: {path.name}")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        output.write(payload)
    Path(output.name).replace(path)


def public_holdout_corpus(directory=None):
    """Fetch official PDFs and use fixed contiguous physical page ranges."""
    directory = Path(directory or Path(tempfile.gettempdir()) / "forge-hub-public-holdout")
    excerpts = directory / "excerpts"
    excerpts.mkdir(parents=True, exist_ok=True)
    paths = []
    for filename, source in SOURCES.items():
        path = excerpts / filename
        if not path.is_file():
            upstream = directory / filename
            if not upstream.is_file():
                with urlopen(source["url"], timeout=60) as response:
                    _save_pdf(upstream, response.read(20_000_001), source["upstream_sha256"])
            raw = upstream.read_bytes()
            if hashlib.sha256(raw).hexdigest() != source["upstream_sha256"]:
                raise ValueError(f"Cached upstream PDF changed: {filename}")
            first, last = source["pages"]
            reader = PdfReader(io.BytesIO(raw))
            writer = PdfWriter()
            for page in reader.pages[first - 1:last]:
                writer.add_page(page)
            # Preserve the metadata bytes used when the excerpts and labels were frozen.
            writer.add_metadata({"/Title": f"{filename} pages {first}?{last}"})
            payload = io.BytesIO()
            writer.write(payload)
            _save_pdf(path, payload.getvalue(), source["excerpt_sha256"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["excerpt_sha256"]:
            raise ValueError(f"Cached holdout excerpt changed: {filename}")
        paths.append(path)
    return sorted(paths)


def prepare(settings, model, directory=None):
    docs = prepare_corpus(public_holdout_corpus(directory), settings, model)
    for document in docs:
        document.update(source_url=SOURCES[document["filename"]]["url"],
                        upstream_page_offset=SOURCES[document["filename"]]["pages"][0] - 1)
    return docs


def load_holdout():
    rows = [json.loads(line) for line in HOLDOUT.read_text(encoding="utf-8").splitlines() if line.strip()]
    if Counter(row["category"] for row in rows) != COUNTS:
        raise ValueError("Holdout category counts changed")
    if len({normalize(row["question"]) for row in rows}) != len(rows):
        raise ValueError("Holdout questions must be unique")
    for row in rows:
        if set(row) != {"question", "gold_chunk_ids", "type", "category"} or not row["question"].strip():
            raise ValueError("Invalid holdout row")
        if len(row["gold_chunk_ids"]) != int(row["category"] != "unanswerable"):
            raise ValueError("Each answerable holdout question must name one chunk")
    return rows


def verify_holdout(rows, documents):
    """Validate evidence ranges against the source bytes as parsed by the app."""
    hashes = {document["filename"]: document["source_sha256"] for document in documents}
    if hashes != {filename: source["excerpt_sha256"] for filename, source in SOURCES.items()}:
        raise ValueError("Holdout requires the pinned PDF corpus")
    chunks = {chunk["id"]: chunk for document in documents for chunk in document["chunks"]}
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    positives = {row["question"] for row in rows if row["gold_chunk_ids"]}
    if set(labels) != positives:
        raise ValueError("Holdout evidence labels do not match the answerable questions")
    for row in rows:
        if not row["gold_chunk_ids"]:
            continue
        chunk = chunks.get(row["gold_chunk_ids"][0])
        label = labels[row["question"]]
        if not chunk or (label["filename"], label["page"]) != (chunk["filename"], chunk["page_number"]):
            raise ValueError(f"Holdout chunk provenance changed: {row['question']}")
        if label["upstream_page"] != chunk["page_number"] + SOURCES[chunk["filename"]]["pages"][0] - 1:
            raise ValueError(f"Holdout publisher page provenance changed: {row['question']}")
        content = chunk["source_content"]
        if row["category"] == "paraphrase" and meaningful_terms(content) & meaningful_terms(row["question"]):
            raise ValueError(f"Holdout paraphrase shares a content keyword: {row['question']}")
        spans = label["evidence_spans"]
        minimum = 2 if row["category"] in {"section-title-dependent", "multi-paragraph"} else 1
        if len(spans) < minimum:
            raise ValueError(f"Holdout question is missing evidence spans: {row['question']}")
        prior_end = 0
        for start, end, digest in spans:
            if not prior_end <= start < end <= len(content):
                raise ValueError(f"Holdout evidence range changed: {row['question']}")
            if hashlib.sha256(content[start:end].encode("utf-8")).hexdigest() != digest:
                raise ValueError(f"Holdout evidence bytes changed: {row['question']}")
            prior_end = end
    return rows
