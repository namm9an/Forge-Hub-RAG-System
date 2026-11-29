"""Use the actual PDF parser, tokenizer and embedding job for isolated evaluations."""

import hashlib
import json
import random
import re
import tempfile
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from urllib.request import urlopen
from uuid import NAMESPACE_URL, UUID, uuid5
from zipfile import ZipFile

from app import db
from app.auth import Principal
from app.documents import _extract_pdf, _hash_text, _prepare_pdf, count_tokens
from app.embeddings import generate_all_missing, get_model_async


CORPUS_URL = "https://www.python.org/ftp/python/doc/3.11.9/python-3.11.9-docs-pdf-a4.zip"
CORPUS_SHA256 = "a3266a250387e79d0afe28002f8525d1d8ddc4f37db6d48861fc87eec99df5fb"
CORPUS_FILES = ("tutorial.pdf", "howto-sorting.pdf", "howto-unicode.pdf")
EVAL_SCHEMA = re.compile(r"forge_(?:hub|rag)_eval_[0-9a-f]{32}\Z")
HEADING = re.compile(r"^(?:CHAPTER\s+\d+|\d+(?:\.\d+){1,4}\.?\s+.{2,90}|#{1,6}\s+.{2,90})$")
BULLET = re.compile(r"^\s*(?:[-*•–]\s+|\d+[.)]\s+)")
CODE = re.compile(r"^\s*(?:>>>|\.\.\.|(?:\$|PS>)\s|(?:[\w.]+\s*=\s*\S))")
KEYWORD = re.compile(r"[a-z][a-z0-9_]{3,}")
COMMON = set(
    "also and any are been before could does each from have into just make many most only over "
    "same some than that their them then there these they this those used want were what when "
    "where which while will with would your because".split()
)


def public_corpus(directory=None):
    """Fetch one pinned public archive and read only the approved ZIP members."""
    directory = Path(directory or Path(tempfile.gettempdir()) / "forge-hub-python3119-corpus")
    directory.mkdir(parents=True, exist_ok=True)
    archive_path = directory.parent / "forge-hub-cpython3119-docs-pdf.zip"
    if not archive_path.exists():
        with urlopen(CORPUS_URL, timeout=60) as response:
            payload = response.read(20_000_001)
        if hashlib.sha256(payload).hexdigest() != CORPUS_SHA256:
            raise ValueError("Unexpected public PDF archive checksum")
        archive_path.write_bytes(payload)
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != CORPUS_SHA256:
        raise ValueError("Unexpected cached public PDF archive checksum")
    with ZipFile(archive_path) as archive:
        paths = []
        for name in CORPUS_FILES:
            path = directory / name
            expected = archive.read(f"docs-pdf/{name}")
            if not path.is_file() or path.read_bytes() != expected:
                with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temporary:
                    temporary.write(expected)
                Path(temporary.name).replace(path)
            paths.append(path)
        return paths


def normalize(text):
    return " ".join(text.casefold().split())


def _boilerplate(pages):
    by_page = {}
    for page, text in pages.items():
        lines = [normalize(line) for line in text.splitlines() if line.strip()]
        by_page[page] = {line for line in lines[:2] + lines[-2:] if len(line) >= 4}
    repeats = Counter(line for endings in by_page.values() for line in endings)
    return {line for line, count in repeats.items() if count >= max(3, len(pages) // 5)}


def _heading_before(chunk, page_text, *, complete_only=False):
    start = page_text.find(chunk)
    if start == -1:
        return ""
    prefix = page_text[:start]
    if complete_only:
        prefix = prefix.rpartition("\n")[0]
    return next((line.strip() for line in reversed(prefix.splitlines())
                 if HEADING.fullmatch(line.strip())), "")


def _probes(pages, tokenizer):
    probes = []
    for page, text in pages.items():
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        table_header = list_intro = None
        code_block = []
        for index, line in enumerate(lines):
            if " | " in line:
                if table_header is None:
                    table_header = line
                else:
                    probes.append((page, "table row with header", (table_header, line)))
            else:
                table_header = None
            if BULLET.match(line):
                if list_intro is None and index and not BULLET.match(lines[index - 1]):
                    list_intro = lines[index - 1]
                if list_intro:
                    probes.append((page, "bullet with intro", (list_intro, line)))
            else:
                list_intro = None
            if CODE.match(line):
                code_block.append(line)
            else:
                if len(code_block) > 1:
                    probes.append((page, "complete code block", tuple(code_block)))
                code_block = []
        if len(code_block) > 1:
            probes.append((page, "complete code block", tuple(code_block)))
        # A text layer without blank lines only establishes page length.
        paragraphs = re.split(r"\n\s*\n", text)
        if len(paragraphs) > 1:
            probes.extend((page, "long paragraph", (paragraph,)) for paragraph in paragraphs
                          if count_tokens(paragraph, tokenizer) >= 500)
    return probes


def _paragraph_type(content, boilerplate, heading, page_has_long):
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if any(" | " in line for line in lines):
        return "table"
    if any(CODE.match(line) for line in lines):
        return "code/config"
    if any(BULLET.match(line) and not HEADING.fullmatch(line) for line in lines):
        return "bullet list"
    if len(lines) <= 2:
        return "short"
    if any(HEADING.fullmatch(line) for line in lines[:2]) or heading:
        return "section-title-dependent"
    if page_has_long:
        return "long"
    if any(normalize(line) in boilerplate for line in lines):
        return "boilerplate-adjacent"
    return "prose"


def prepare_corpus(paths, settings, model, *, size=None, prepend_headings=False):
    """Reparse and rechunk each PDF with an explicit test-only token budget."""
    tokenizer = model.tokenizer
    embedding_cap = min(int(model.max_seq_length), int(tokenizer.model_max_length))
    requested = settings.chunk_size_tokens if size is None else size
    effective = min(requested, embedding_cap if size is None else tokenizer.model_max_length)
    overlap = settings.chunk_overlap_tokens if size is None else round(effective / 8)
    documents = []
    for path in map(Path, paths):
        raw = path.read_bytes()
        source_hash = hashlib.sha256(raw).hexdigest()
        variant = f"{path.name}:{source_hash}:{requested}:{effective}:{overlap}:{prepend_headings}"
        pages, _ = _extract_pdf(raw, settings)
        pages = dict(pages)
        document = _prepare_pdf(
            raw, path.name, settings.model_copy(update={"chunk_overlap_tokens": overlap}), tokenizer, effective,
        )
        boilerplate = _boilerplate(pages)
        probes = _probes(pages, tokenizer)
        long_pages = {page for page, kind, _ in probes if kind == "long paragraph"}
        original_hashes = {chunk["content_hash"] for chunk in document["chunks"]}
        prior_heads, last_heading = {}, ""
        for number, text in pages.items():
            prior_heads[number] = last_heading
            last_heading = next((
                line.strip() for line in reversed(text.splitlines()) if HEADING.fullmatch(line.strip())
            ), last_heading)
        prepended = 0
        for chunk in document["chunks"]:
            base = chunk["content"]
            page = chunk["page_number"]
            heading = _heading_before(base, pages[page])
            kind = _paragraph_type(base, boilerplate, heading, page in long_pages)
            if prepend_headings and kind == "short":
                heading = _heading_before(base, pages[page], complete_only=True) or prior_heads[page]
                if heading and heading not in base and normalize(base) not in boilerplate:
                    text = f"{heading}\n{base}"
                    tokens = count_tokens(text, tokenizer)
                    digest = _hash_text(text)
                    if tokens <= effective and digest not in original_hashes:
                        chunk.update(content=text, content_hash=digest, token_count=tokens)
                        original_hashes.add(digest)
                        prepended += 1
            chunk.update(
                id=str(uuid5(NAMESPACE_URL, f"{variant}:{chunk['chunk_index']}:{chunk['content_hash']}")),
                source_content=base, type=kind, filename=path.name,
            )
        document.update(
            id=str(uuid5(NAMESPACE_URL, variant)), source_sha256=source_hash, requested_tokens=requested,
            effective_tokens=effective, overlap_tokens=overlap, embedding_tokens=embedding_cap,
            pages=pages, structure_probes=probes, boilerplate=boilerplate, headings_prepended=prepended,
        )
        documents.append(document)
    return documents


async def ingest_corpus(pool_or_connection, documents, session_id, model, settings, *, owner="rag-evaluation"):
    """Insert deterministic document/chunk IDs and invoke the production embedding job."""
    resource = pool_or_connection.acquire() if hasattr(pool_or_connection, "acquire") else nullcontext(pool_or_connection)
    expected = sum(len(document["chunks"]) for document in documents)
    async with resource as connection:
        if not EVAL_SCHEMA.fullmatch(await connection.fetchval("SELECT current_schema()") or ""):
            raise ValueError("Corpus ingestion requires an isolated evaluation schema")
        if model is not await get_model_async(settings):
            raise ValueError("Corpus model must match the active application encoder")
        async with connection.transaction():
            await connection.execute(
                "INSERT INTO sessions (session_id, user_id, total_documents) VALUES ($1, $2, $3)",
                session_id, owner, len(documents),
            )
            for document in documents:
                doc_id = UUID(document["id"])
                await connection.execute(
                    "INSERT INTO documents (id, session_id, filename, file_size, total_pages) VALUES ($1,$2,$3,$4,$5)",
                    doc_id, session_id, document["filename"], document["file_size"], document["total_pages"],
                )
                await connection.executemany(
                    """INSERT INTO chunks (id, document_id, chunk_index, content, content_hash, page_number,
                                           token_count, page_numbers, heading) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)""",
                    [(UUID(row["id"]), doc_id, row["chunk_index"], row["content"], row["content_hash"],
                      row["page_number"], row["token_count"], row["page_numbers"], row.get("heading", ""))
                     for row in document["chunks"]],
                )
            token = db._transaction_connection.set(connection)
            try:
                generated = 0
                while generated < expected:
                    result = await generate_all_missing(
                        session_id=session_id, x_session_id=None, settings=settings, principal=Principal(owner),
                    )
                    if result["generated"] == 0:
                        raise RuntimeError("Production embedding job left chunks unembedded")
                    generated += result["generated"]
            finally:
                db._transaction_connection.reset(token)
    return generated if expected else 0


def _match_anchors(anchors, documents):
    matches = []
    for anchor in anchors:
        text = normalize(anchor["text"])
        matches.append({
            chunk["id"] for document in documents if document["filename"] == anchor["filename"]
            for chunk in document["chunks"] if anchor.get("page") is None or anchor["page"] in chunk["page_numbers"]
            if text and text in normalize(chunk["source_content"])
        })
    return matches


def _category_keywords(text):
    return set(KEYWORD.findall(text.casefold())) - COMMON


async def build_golden(documents, ask_questions, authored=(), *, seed=2026, sample_count=100):
    """Create exact-source labels before examining any retrieval output."""
    all_chunks = [chunk for document in documents for chunk in document["chunks"]]
    selected = random.Random(seed).sample(all_chunks, min(sample_count, len(all_chunks)))
    generated = await ask_questions(selected)
    rows, evidence = [], {}
    seen = set()
    rejected = Counter()
    covered = set()

    def append(question, matches, kind, category, anchors):
        question = question.strip()
        key = normalize(question)
        if not key or key in seen:
            rejected[f"{category} empty or duplicate question"] += 1
            return False
        seen.add(key)
        rows.append(dict(question=question, gold_chunk_ids=sorted(matches), type=kind, category=category))
        evidence[question] = anchors
        return True

    for chunk in selected:
        for row in generated.get(chunk["id"], [])[:2]:
            quote = str(row.get("evidence", "")).strip()
            if not normalize(quote) or normalize(quote) not in normalize(chunk["source_content"]):
                rejected["generated missing exact supporting quote"] += 1
                continue
            anchor = dict(filename=chunk["filename"], page=chunk["page_number"], text=quote)
            if append(str(row.get("question", "")), {chunk["id"]}, chunk["type"], "generated", [anchor]):
                covered.add(chunk["id"])
    for row in authored:
        anchors = row.get("anchors", [])
        hits = _match_anchors(anchors, documents)
        if row["category"] == "unanswerable":
            if anchors:
                raise ValueError("Unanswerable golden questions cannot include evidence anchors")
            append(row["question"], set(), row.get("type", "unanswerable"), row["category"], [])
            continue
        if not anchors or not all(hits):
            rejected[f"{row['category']} missing exact supporting quote"] += 1
            continue
        matches = set.union(*hits)
        chunks = [chunk for chunk in all_chunks if chunk["id"] in matches]
        if row["category"] == "paraphrase":
            shared = _category_keywords(row["question"]) & set.union(*(
                _category_keywords(chunk["source_content"]) for chunk in chunks
            ))
            if shared:
                rejected["paraphrase shared content words"] += 1
                continue
        kind = row.get("type", "multi-paragraph answer" if len(anchors) > 1 else chunks[0]["type"])
        append(row["question"], matches, kind, row["category"], anchors)
    return rows, evidence, dict(
        seed=seed, corpus_chunks=len(all_chunks), requested_sample=sample_count, sampled=len(selected),
        sampled_with_questions=len(covered), categories=dict(Counter(row["category"] for row in rows)),
        types=dict(Counter(row["type"] for row in rows)), rejected=dict(rejected),
    )


def remap_golden(golden, evidence, variant):
    """Remap actual evidence rather than trusting chunk indices to stay stable."""
    rows, unmapped = [], []
    for row in golden:
        anchors = evidence[row["question"]]
        hits = _match_anchors(anchors, variant)
        if row["gold_chunk_ids"] and (not hits or not all(hits)):
            unmapped.append(row["question"])
            continue
        rows.append(dict(row, gold_chunk_ids=sorted(set.union(*hits)) if hits else []))
    return rows, unmapped


def count_unmapped_misses(metrics, golden, unmapped):
    """Keep unrepresentable positive queries in the comparison denominator."""
    missing = set(unmapped)
    rows = [row for row in golden if row["gold_chunk_ids"] and row["question"] in missing]
    if not rows:
        return

    def include_zeroes(group, count, names):
        n = group.get("n", 0)
        group["n"] = n + count
        group["total"] = group.get("total", 0) + count
        for name in names:
            group[name] = (group.get(name) or 0.0) * n / group["n"]

    for config in metrics.values():
        names = tuple(name for name in config["overall"] if name not in {"n", "total"})
        include_zeroes(config["overall"], len(rows), names)
        for field in ("type", "category"):
            for label, count in Counter(row[field] for row in rows).items():
                include_zeroes(config[f"by_{field}"].setdefault(label, {}), count, names)


def structure_checks(documents, evidence=None):
    checks = defaultdict(lambda: {"checked": 0, "together": 0, "split_examples": []})
    for document in documents:
        for page, kind, parts in document["structure_probes"]:
            normalized = tuple(map(normalize, parts))
            chunks = [
                normalize(chunk["source_content"])
                for chunk in document["chunks"] if page in chunk["page_numbers"]
            ]
            result = checks[kind]
            result["checked"] += 1
            together = any(all(part in content for part in normalized) for content in chunks)
            result["together"] += together
            if not together and len(result["split_examples"]) < 3:
                result["split_examples"].append(f"{document['filename']} page {page}")
    for question, anchors in (evidence or {}).items():
        if len(anchors) < 2:
            continue
        result = checks["multi-paragraph answer"]
        result["checked"] += 1
        together = bool(set.intersection(*_match_anchors(anchors, documents)))
        result["together"] += together
        if not together and len(result["split_examples"]) < 3:
            result["split_examples"].append(question)
    return dict(checks)


def authored_questions():
    return json.loads(Path(__file__).with_name("authored.json").read_text(encoding="utf-8"))


def select_original_tuning(rows, labels):
    expected = labels["metadata"]["cohorts"]["original_tuning_case_ids"]
    by_id = {labels["case_ids"][row["question"]]: row for row in rows}
    return [by_id[cid] for cid in expected]
