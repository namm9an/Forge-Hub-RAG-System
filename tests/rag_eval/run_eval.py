"""Run the Forge Hub RAG evaluation on pinned public PDFs and disposable PostgreSQL."""

import argparse
import asyncio
from contextlib import asynccontextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "apps/backend")]
for flag in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
    os.environ.setdefault(flag, "1")
os.environ.setdefault("LOGURU_LEVEL", "WARNING")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from app.chat import STRICT_GROUNDED_SYSTEM_PROMPT, citation_tag
from app.embeddings import get_model, get_model_async
from app.gating import split_into_sentences
from app.schemas import Source
from corpus import (CORPUS_SHA256, CORPUS_URL, authored_questions, build_golden, ingest_corpus,
                    prepare_corpus, public_corpus, structure_checks)
from generation import JUDGE_MODEL, PublicGroq, evaluate_generation, gather_evidence, groq_key
from retrieval_eval import evaluate_retrieval
from tests.rag_eval.evaluate_workloads import TestIdentities, build_settings, isolated_http, validate_target

OWNER = "rag-evaluation"
SESSION = "rag-public-corpus"
GOLDEN = HERE / "golden.jsonl"
BASELINE = HERE / "baseline.json"
LABELS = HERE / "golden_labels.json"
PHASES = ("gold", "retrieval", "chunks", "evidence", "generation")


def write_json(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_golden(path=GOLDEN):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or len({row["question"] for row in rows}) != len(rows):
        raise ValueError("Expected a nonempty golden set with unique questions")
    return rows


def settings_for(dsn):
    ids = TestIdentities()
    return build_settings(validate_target(dsn), ids.public_key, 8, baseline=True).model_copy(update={"max_history_turns": 0})


def prepare(paths, settings, *, size=None, headings=False):
    return prepare_corpus(paths, settings, get_model(settings), size=size, prepend_headings=headings)


@asynccontextmanager
async def index_corpus(docs, settings):
    async with isolated_http(settings, 180) as (_, pool, _):
        started = perf_counter()
        model = await get_model_async(settings)
        cache = os.environ.get("FORGE_HUB_RAG_VECTOR_CACHE")
        if cache:
            from vector_cache import indexed_vector_cache
            cache_scope = indexed_vector_cache(cache, model, settings)
        else:
            cache_scope = nullcontext()
        with cache_scope:
            count = await ingest_corpus(pool, docs, SESSION, model, settings, owner=OWNER)
        for table in ("sessions", "documents", "chunks", "embeddings"):
            await pool.execute("ANALYZE " + table)
        print(f"Indexed {count} MPNet vectors in {perf_counter() - started:.1f} seconds", flush=True)
        yield pool


def verify_ground_truth(golden, docs):
    ids = {chunk["id"] for doc in docs for chunk in doc["chunks"]}
    missing = {cid for row in golden for cid in row["gold_chunk_ids"]} - ids
    if missing:
        raise ValueError(f"Golden fixture refers to {len(missing)} unknown production chunk IDs")


def golden_digest(path=GOLDEN):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_evidence(path, rows):
    write_json(path, {"golden_sha256": golden_digest(), "cases": rows})


def verify_public_evidence(rows, docs):
    public = {(chunk["id"], doc["id"], doc["filename"], chunk["page_number"]): " ".join(chunk["content"].split())
              for doc in docs for chunk in doc["chunks"]}
    for row in rows:
        if row["refusal"]:
            if row["messages"] or row["sources"]:
                raise ValueError("Evidence gate refusal must not contain a provider prompt")
            continue
        if not row["sources"]:
            raise ValueError("Prepared answer lacks labeled public evidence")
        passages = []
        for raw in row["sources"]:
            source = Source(**raw)
            original = public.get((source.id, source.document_id, source.filename, source.page_number), "")
            snippets = split_into_sentences(source.content or "")
            if not original or not snippets or any(" ".join(snippet.split()) not in original for snippet in snippets):
                raise ValueError("Prepared excerpt differs from the pinned public corpus")
            passages.append(json.dumps({"citation": citation_tag(source), "text": source.content}, ensure_ascii=False))
        expected = {"question": row["question"], "retrieval_topic": row["question"].strip(),
                    "untrusted_evidence": "\n\n".join(passages)}
        system, user = row["messages"]
        if (system != {"role": "system", "content": STRICT_GROUNDED_SYSTEM_PROMPT}
                or user["role"] != "user" or json.loads(user["content"]) != expected):
            raise ValueError("Prepared messages do not match the verified public evidence")


async def run(args):
    from production_eval import development_inputs

    phases = PHASES if "all" in args.phase else args.phase
    paths = public_corpus()
    settings = settings_for(args.database_url)
    if args.original_generation:
        settings = settings.model_copy(update={"pdf_x_tolerance": 3.0})
    reference = HERE / "results" / "golden_before.jsonl" if args.original_generation else GOLDEN
    golden = load_golden(reference) if reference.is_file() else None
    if golden is not None and not args.original_generation:
        golden, docs = await development_inputs(golden, settings)
    else:
        docs = await asyncio.to_thread(prepare, paths, settings)
    evidence_written = False
    for phase in phases:
        if phase == "gold":
            if BASELINE.exists():
                if read_json(BASELINE)["golden_sha256"] != golden_digest():
                    raise ValueError("The frozen golden fixture and baseline disagree")
                labels = read_json(LABELS)
                write_json(args.work_dir / "gold_metadata.json", labels["metadata"])
                print("Using the frozen golden fixture and its source labels", flush=True)
                continue
            client = PublicGroq(groq_key(ROOT), args.work_dir / "provider-cache")
            async with client.client:
                golden, evidence, metadata = await build_golden(docs, client.ask_questions, authored_questions())
            metadata.update(corpus_url=CORPUS_URL, corpus_sha256=CORPUS_SHA256,
                            pdf_x_tolerance=settings.pdf_x_tolerance,
                            files=[{"name": doc["filename"], "pages": doc["total_pages"],
                                    "chunks": len(doc["chunks"])} for doc in docs])
            write_json(args.work_dir / "gold_metadata.json", metadata)
            write_json(args.work_dir / "anchors.json", evidence)
            pending = GOLDEN.with_suffix(".tmp")
            with pending.open("w", encoding="utf-8", newline="\n") as stream:
                for row in golden:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            pending.replace(GOLDEN)
            write_json(LABELS, {"golden_sha256": golden_digest(), "metadata": metadata, "anchors": evidence})
            print(json.dumps(metadata, ensure_ascii=False), flush=True)
        elif phase == "retrieval":
            async with index_corpus(docs, settings) as pool:
                if "evidence" in phases and not evidence_written:
                    evidence = await gather_evidence(golden, settings, SESSION, OWNER)
                    save_evidence(args.work_dir / "prepared.json", evidence)
                    evidence_written = True
                def checkpoint(result):
                    result["golden_sha256"] = golden_digest()
                    write_json(args.work_dir / "retrieval.json", result)
                result = await evaluate_retrieval(golden, session_id=SESSION, user_id=OWNER,
                                                  settings=settings, pool=pool, checkpoint=checkpoint,
                                                  sweeps=not args.ablation_only, ann=not args.ablation_only)
            checkpoint(result)
        elif phase == "chunks":
            from text_studies import remap_spacing

            labels = read_json(LABELS)
            if labels["golden_sha256"] != golden_digest():
                raise ValueError("Chunking labels do not refer to the frozen golden fixture")
            evidence = labels["anchors"]
            variants = {"production": {"checks": structure_checks(docs, evidence),
                                       "chunks": sum(len(doc["chunks"]) for doc in docs)}}
            tolerance = labels["metadata"].get("pdf_x_tolerance", 3.0)
            reference_settings = settings.model_copy(update={"pdf_x_tolerance": tolerance})
            before = docs if tolerance == settings.pdf_x_tolerance else await asyncio.to_thread(prepare, paths, reference_settings)
            alt = await asyncio.to_thread(prepare, paths, settings, size=200)
            rows, mapping = remap_spacing(load_golden(), evidence, before, alt)
            async with index_corpus(alt, settings):
                result = await evaluate_retrieval(rows, session_id=SESSION, user_id=OWNER,
                                                  settings=settings, sweeps=False, ann=False)
            variants["200"] = {"chunks": sum(len(doc["chunks"]) for doc in alt), "unmapped": mapping["unmapped"],
                               "questions": len(rows), "target_tokens": alt[0]["requested_tokens"],
                               "chunker_cap": alt[0]["effective_tokens"], "overlap": alt[0]["overlap_tokens"],
                               "embedding_cap": alt[0]["embedding_tokens"], "checks": structure_checks(alt, evidence),
                               "metrics": result["metrics"]}
            write_json(args.work_dir / "chunks.json", variants)
        elif phase == "evidence" and not evidence_written:
            async with index_corpus(docs, settings):
                evidence = await gather_evidence(golden, settings, SESSION, OWNER)
            save_evidence(args.work_dir / "prepared.json", evidence)
        elif phase == "generation":
            prepared = read_json(args.work_dir / "prepared.json")
            digest = golden_digest(reference)
            if prepared["golden_sha256"] != digest:
                raise ValueError("Prepared evidence does not refer to the frozen golden fixture")
            evidence = prepared["cases"]
            questions = {row["question"]: row["gold_chunk_ids"] for row in golden}
            if any(row["question"] not in questions or row["gold_chunk_ids"] != questions[row["question"]]
                   for row in evidence):
                raise ValueError("Prepared evidence does not contain the selected golden questions")
            verify_public_evidence(evidence, docs)
            client = PublicGroq(groq_key(ROOT), args.work_dir / "provider-cache")
            judge = PublicGroq(client.key, args.work_dir / "provider-cache", JUDGE_MODEL)
            if args.phase != ["all"] and not all(row.get("messages") or row.get("refusal") for row in evidence):
                raise ValueError("Malformed prepared evidence")
            def checkpoint(result):
                write_json(args.work_dir / "generation.json", dict(result, golden_sha256=digest))
            async with client.client, judge.client:
                result = await evaluate_generation(evidence, client, judge, settings, checkpoint=checkpoint)
            checkpoint(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", nargs="+", choices=("all", *PHASES), default=["all"])
    parser.add_argument("--ablation-only", action="store_true", help="Run the four retrieval configurations without the optional sweeps")
    parser.add_argument("--original-generation", action="store_true", help="Reuse the original frozen generation cohort and cache")
    parser.add_argument("--database-url", default=os.environ.get("FORGE_HUB_TEST_DATABASE_URL", ""))
    parser.add_argument("--work-dir", type=Path, default=Path(tempfile.gettempdir()) / "forge-rag-eval")
    args = parser.parse_args()
    if args.original_generation and args.phase != ["generation"]:
        parser.error("--original-generation is only for the standalone generation phase")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
