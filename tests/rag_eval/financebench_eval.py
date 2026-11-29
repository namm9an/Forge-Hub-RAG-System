"""Measure FinanceBench evidence-page retrieval with the real local RAG stack."""

import argparse
import asyncio
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
from importlib import import_module
from io import BytesIO
import json
import os
from pathlib import Path
import random
from statistics import mean
from tempfile import gettempdir
from time import perf_counter
from urllib.request import urlopen
from uuid import NAMESPACE_URL, uuid5

from pypdf import PdfReader, PdfWriter

from fusion_scores_eval import convex_scores, power_estimate
from run_eval import OWNER, SESSION, index_corpus, settings_for, write_json
from app.documents import _prepare_pdf
from app.embeddings import get_model
from app.gating import get_reranker
from retrieval_eval import elapsed, ids, latency, trace_retrieval
from statistics_eval import paired_bootstrap


REVISION = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
SOURCE = "data/financebench_open_source.jsonl"
API = "https://api.github.com/repos/patronus-ai/financebench/git/trees/" + REVISION + "?recursive=1"
RAW = f"https://raw.githubusercontent.com/patronus-ai/financebench/{REVISION}/"
CACHE = Path(gettempdir()) / "forge-hub-financebench-cc39aeb4"
SEED = 20261128


def fetch_corpus(cache):
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / "sources.json"
    if manifest.is_file():
        entries = json.loads(manifest.read_text(encoding="utf-8"))
    else:
        with urlopen(API, timeout=30) as response:
            entries = {row["path"]: row for row in json.load(response)["tree"] if row["type"] == "blob"}

    def fetch(name):
        entry = entries[name]
        path = cache / Path(name).name
        if path.is_file():
            payload = path.read_bytes()
        else:
            with urlopen(RAW + name, timeout=90) as response:
                payload = response.read(entry["size"] + 1)
        git_blob = sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
        if len(payload) != entry["size"] or git_blob != entry["sha"]:
            raise ValueError(f"Unexpected FinanceBench blob {name}")
        if not path.is_file():
            temporary = path.with_suffix(path.suffix + ".download")
            temporary.write_bytes(payload)
            temporary.replace(path)
        return {"url": RAW + name, "sha256": sha256(payload).hexdigest(), "git_blob": git_blob, "bytes": len(payload)}

    source = fetch(SOURCE)
    labels = [json.loads(line) for line in (cache / Path(SOURCE).name).read_text(encoding="utf-8").splitlines() if line]
    if len(labels) != 150 or len({row["financebench_id"] for row in labels}) != len(labels):
        raise ValueError("Expected all 150 annotated public cases")
    relevant = defaultdict(set)
    for row in labels:
        for evidence in row["evidence"]:
            relevant[evidence["doc_name"] + ".pdf"].add(evidence["evidence_page_num"])
    paths = [f"pdfs/{name}" for name in sorted(relevant)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        provenance = {Path(name).name: value for name, value in zip(paths, pool.map(fetch, paths), strict=True)}
    if not manifest.is_file():
        write_json(manifest, {name: entries[name] for name in (SOURCE, *paths)})
    return labels, relevant, source, provenance


def page_selection(gold, page_count, generator, *, compact=False):
    # Nearby and random non-evidence pages broaden the pool without using query text.
    neighbors = {neighbor for page in gold for neighbor in (page - 1, page + 1)
                 if 0 <= neighbor < page_count} - gold
    others = sorted(set(range(page_count)) - gold - neighbors)
    random_count = 1 if compact else len(gold)
    if compact:
        neighbors = set(generator.sample(sorted(neighbors), min(1, len(neighbors))))
    return sorted(gold | neighbors | set(generator.sample(others, min(random_count, len(others)))))


def prepare_documents(cache, relevant, provenance, settings, *, full_documents, compact_pages):
    model = get_model(settings)
    tokenizer = model.tokenizer
    tokens = min(settings.chunk_size_tokens, model.max_seq_length, tokenizer.model_max_length)
    generator = random.Random(SEED)
    documents, chunk_pages, inventory = [], {}, {}
    for index, (name, gold) in enumerate(sorted(relevant.items()), 1):
        source = (cache / name).read_bytes()
        reader = PdfReader(BytesIO(source))
        page_count = len(reader.pages)
        if not gold or min(gold) < 0 or max(gold) >= page_count:
            raise ValueError(f"FinanceBench evidence pages outside PDF {name}")
        if full_documents:
            page_indexes, payload = list(range(page_count)), source
        else:
            page_indexes = page_selection(gold, page_count, generator, compact=compact_pages)
            writer, target = PdfWriter(), BytesIO()
            for page in page_indexes:
                writer.add_page(reader.pages[page], excluded_keys=("/Annots", "/B"))
            writer.write(target)
            payload = target.getvalue()
        parser_settings = settings
        if full_documents and page_count > settings.max_pages_per_document:
            parser_settings = settings.model_copy(update={"max_pages_per_document": page_count})
        parsed = _prepare_pdf(payload, name, parser_settings, tokenizer, tokens)
        document_id = uuid5(NAMESPACE_URL, f"financebench:{name}:{provenance[name]['sha256']}:{page_indexes}")
        for chunk in parsed["chunks"]:
            chunk["id"] = str(uuid5(document_id, f"{chunk['chunk_index']}:{chunk['content_hash']}"))
            if "\x00" in chunk["content"]:
                # Two pinned filings contain U+0000, which PostgreSQL text rejects.
                chunk["content"] = chunk["content"].replace("\x00", "\ufffd")
                chunk["content_hash"] = sha256(chunk["content"].strip().encode()).hexdigest()
            chunk["page_numbers"] = [page_indexes[number - 1] + 1 for number in chunk["page_numbers"]]
            chunk["page_number"] = chunk["page_numbers"][0]
            chunk_pages[chunk["id"]] = {(name, number) for number in chunk["page_numbers"]}
        parsed.update(id=str(document_id), total_pages=page_count, file_size=len(source))
        documents.append(parsed)
        inventory[name] = {**provenance[name], "original_pages": page_count,
                           "indexed_page_numbers": [page + 1 for page in page_indexes], "chunks": len(parsed["chunks"])}
        if index % 10 == 0 or index == len(relevant):
            print(f"Prepared FinanceBench PDFs {index}/{len(relevant)}", flush=True)
    return documents, chunk_pages, inventory


def page_metrics(ranking, gold, chunk_pages):
    found = set()
    reciprocal = 0.0
    for rank, cid in enumerate(ranking[:5], 1):
        hits = gold & chunk_pages[cid]
        if hits and not reciprocal:
            reciprocal = 1 / rank
        found.update(hits)
    return {"mrr@5": reciprocal, "hit@5": float(bool(found)), "evidence_recall@5": len(found) / len(gold),
            "all_evidence@5": float(found == gold)}


def summarize(records, modes):
    groups = {label: [row for row in records if row["question_type"] == label]
              for label in sorted({row["question_type"] for row in records})}
    summary = {}
    for label, group in {"overall": records, **groups}.items():
        summary[label] = {"n": len(group), **{mode: {name: mean(row["metrics"][mode][name] for row in group)
                          for name in group[0]["metrics"][mode]} for mode in modes}}
    return summary


async def evaluate(labels, settings, chunk_pages, *, dense_weight):
    chat = import_module("app.chat")
    reranker = get_reranker(settings.reranker_model, settings.reranker_max_length)
    top_k = settings.top_k_results
    width = max(top_k * 3, settings.reranker_candidate_pool)
    covered = set.union(*chunk_pages.values())
    records = []
    for index, case in enumerate(labels, 1):
        query = case["question"]
        gold = {(row["doc_name"] + ".pdf", row["evidence_page_num"] + 1) for row in case["evidence"]}
        candidates_start = perf_counter()
        candidates = await chat._perform_hybrid_retrieval(query, SESSION, top_k, settings, user_id=OWNER)
        rerank_start = perf_counter()
        ranked = await chat._rank_parent_candidates(reranker, settings, query=query, candidates=candidates,
                                                    top_k=top_k, session_id=SESSION, user_id=OWNER)
        rerank_ms = elapsed(rerank_start)
        pipeline_ms = elapsed(candidates_start)
        if candidates and reranker.backend != "flashrank":
            raise RuntimeError("FinanceBench must use the actual FlashRank neural model")
        trace, _ = await trace_retrieval(query, SESSION, OWNER, settings, width)
        variants = {"dense": ids(trace["pgvector"]), "rrf": ids(trace["hybrid"]), "flashrank": ids(ranked)}
        if dense_weight is not None:
            variants["score_fusion"] = convex_scores(trace, dense_weight=dense_weight)
        records.append({"id": case["financebench_id"], "question_type": case["question_type"],
                        "reasoning": case["question_reasoning"], "missing_gold_pages": sorted(gold - covered),
                        "metrics": {mode: page_metrics(order, gold, chunk_pages) for mode, order in variants.items()},
                        "pipeline_ms": pipeline_ms, "rerank_ms": rerank_ms, "candidates": len(candidates)})
        if index % 25 == 0 or index == len(labels):
            print(f"FinanceBench queries {index}/{len(labels)}", flush=True)
    comparisons = {"rrf_to_flashrank": ("rrf", "flashrank"), "dense_to_rrf": ("dense", "rrf")}
    if dense_weight is not None:
        comparisons["rrf_to_score_fusion"] = ("rrf", "score_fusion")
    effects = {}
    for name, (before, after) in comparisons.items():
        effects[name] = {}
        for metric in ("mrr@5", "hit@5", "evidence_recall@5"):
            left, right = ([row["metrics"][mode][metric] for row in records] for mode in (before, after))
            effects[name][metric] = {"interval": paired_bootstrap(left, right), "power": power_estimate(left, right)}
    return {"records": records, "metrics": summarize(records, tuple(variants)), "paired_effects": effects,
            "cases_with_missing_gold_pages": sum(bool(row["missing_gold_pages"]) for row in records),
            "latency_ms": {stage: latency([row[stage] for row in records]) for stage in ("pipeline_ms", "rerank_ms")}}


async def run(args):
    import torch

    settings = settings_for(os.environ.get("FORGE_HUB_TEST_DATABASE_URL", ""))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    labels, relevant, source, provenance = await asyncio.to_thread(fetch_corpus, args.cache)
    documents, page_map, inventory = await asyncio.to_thread(prepare_documents, args.cache, relevant, provenance, settings,
                                                           full_documents=args.full_documents,
                                                           compact_pages=args.compact_pages)
    if args.full_documents:
        scope = "full source PDFs"
    elif args.compact_pages:
        scope = "all evidence pages plus up to one adjacent and one seeded unrelated page per source PDF"
    else:
        scope = "evidence pages plus adjacent and seeded random distractors"
    configured_threads = torch.get_num_threads()
    result = {"revision": REVISION, "labels": source, "page_seed": SEED, "source_document_count": len(documents),
              "scope": scope, "offline_index_torch_threads": args.index_threads,
              "ranking_torch_threads": configured_threads,
              "source_pdfs": inventory, "documents_total_pages": sum(row["original_pages"] for row in inventory.values()),
              "documents_indexed_pages": sum(len(row["indexed_page_numbers"]) for row in inventory.values()),
              "documents_indexed_chunks": len(page_map), "answerable_questions": len(labels),
              "same_document_questions_correlated": True, "uses_page_labels": True,
              "reranker_max_length": settings.reranker_max_length, "reranker_candidate_pool": settings.reranker_candidate_pool,
              "score_fusion_dense_weight": args.dense_weight}
    write_json(args.output, result)
    torch.set_num_threads(args.index_threads)
    try:
        async with index_corpus(documents, settings):
            torch.set_num_threads(configured_threads)
            result.update(await evaluate(labels, settings, page_map, dense_weight=args.dense_weight))
    finally:
        torch.set_num_threads(configured_threads)
    write_json(args.output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dense-weight", type=float, choices=(0.2, 0.4, 0.6, 0.8))
    corpus_scope = parser.add_mutually_exclusive_group()
    corpus_scope.add_argument("--full-documents", action="store_true")
    corpus_scope.add_argument("--compact-pages", action="store_true")
    parser.add_argument("--index-threads", type=int, choices=(1, 2), default=1)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
