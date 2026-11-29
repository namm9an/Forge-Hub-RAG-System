"""Measure the same configured ranking path as chat before evidence packing."""

import asyncio
import argparse
from hashlib import sha256
from importlib import import_module
import os
from pathlib import Path
from time import perf_counter

from run_eval import (BASELINE, GOLDEN, LABELS, OWNER, SESSION, index_corpus, load_golden, prepare, public_corpus,
                      read_json, settings_for, verify_ground_truth, write_json)
from corpus import CORPUS_SHA256
from retrieval_eval import elapsed, ids, latency, metrics


async def production_rankings(cases, settings):
    chat = import_module("app.chat")
    from app.gating import get_reranker

    top_k = settings.top_k_results
    reranker = get_reranker(settings.reranker_model, settings.reranker_max_length)
    records, retrieval_times, rerank_times, pipeline_times = [], [], [], []
    for case in cases:
        query = case["question"]
        started = perf_counter()
        candidates = await chat._perform_hybrid_retrieval(query, SESSION, top_k, settings, user_id=OWNER)
        retrieval_ms = elapsed(started)
        rerank_start = perf_counter()
        ranked = await chat._rank_parent_candidates(reranker, settings, query=query, candidates=candidates, top_k=top_k,
                                                    session_id=SESSION, user_id=OWNER)
        if candidates and reranker.backend != "flashrank":
            raise RuntimeError("Production regression requires the configured FlashRank model")
        rerank_ms, pipeline_ms = elapsed(rerank_start), elapsed(started)
        records.append({**case, "rankings": {"flashrank": ids(ranked)}, "pipeline_ms": pipeline_ms})
        retrieval_times.append(retrieval_ms)
        rerank_times.append(rerank_ms)
        pipeline_times.append(pipeline_ms)
    return {"cases": records, "metrics": metrics(cases, [row["rankings"]["flashrank"] for row in records]),
            "retrieval_ms": latency(retrieval_times), "rerank_ms": latency(rerank_times), "pipeline_ms": latency(pipeline_times)}


async def evaluate_production_dev(cases, settings):
    cases, docs = await development_inputs(cases, settings)
    async with index_corpus(docs, settings):
        result = await production_rankings(cases, settings)
    from app.embeddings import get_model
    from text_studies import heading_counts

    return dict(result, heading_counts=heading_counts(docs, get_model(settings)))


async def development_inputs(cases, settings, labels_path=LABELS):
    paths = public_corpus()
    docs = await asyncio.to_thread(prepare, paths, settings)
    labels = read_json(labels_path)
    reference_tolerance = labels.get("metadata", {}).get("pdf_x_tolerance", 3.0)
    if settings.pdf_x_tolerance == reference_tolerance:
        verify_ground_truth(cases, docs)
        return cases, docs
    from text_studies import remap_spacing

    reference = settings.model_copy(update={"pdf_x_tolerance": reference_tolerance})
    baseline = await asyncio.to_thread(prepare, paths, reference)
    verify_ground_truth(cases, baseline)
    cases, _ = remap_spacing(cases, labels["anchors"], baseline, docs)
    return cases, docs


async def holdout_inputs(settings):
    import holdout
    from app.embeddings import get_model

    model = await asyncio.to_thread(get_model, settings)
    docs = await asyncio.to_thread(holdout.prepare, settings, model)
    cases = holdout.load_holdout()
    if getattr(settings, "pdf_x_tolerance", 3.0) == 3.0:
        holdout.verify_holdout(cases, docs)
        return cases, docs
    from text_studies import holdout_input, remap_spacing

    reference = settings.model_copy(update={"pdf_x_tolerance": 3.0})
    baseline = await asyncio.to_thread(holdout.prepare, reference, model)
    cases, anchors, _ = holdout_input(baseline)
    cases, _ = remap_spacing(cases, anchors, baseline, docs)
    return cases, docs


def baseline_snapshot(result, settings):
    scores = result["metrics"]["overall"]
    return {
        "golden_sha256": sha256(GOLDEN.read_bytes()).hexdigest(),
        "golden_labels_sha256": sha256(LABELS.read_bytes()).hexdigest(), "corpus_sha256": CORPUS_SHA256,
        "ranking": {
            "embedding_model": settings.embedding_model, "reranker_model": settings.reranker_model,
            "reranker_max_length": settings.reranker_max_length, "reranker_workers": settings.reranker_workers,
            "candidate_pool": max(settings.top_k_results * 3, settings.reranker_candidate_pool),
            "dense_pool_size": min(10, max(settings.top_k_results * 3, settings.reranker_candidate_pool) // 2),
            "top_k": settings.top_k_results, "rrf_k": settings.rrf_k,
            "dense_weight": settings.dense_weight, "sparse_weight": settings.sparse_weight,
            "rerank_blend": 1.0, "pdf_x_tolerance": settings.pdf_x_tolerance,
        },
        "answerable_questions": scores["n"], "recall@5": scores["recall@5"], "mrr": scores["mrr"],
    }


async def run(args):
    from corpus import select_original_tuning

    settings = settings_for(os.environ.get("FORGE_HUB_TEST_DATABASE_URL", ""))
    result = {}
    if args.cohort in ("dev", "both"):
        cases, labels = load_golden(), read_json(LABELS)
        original = {row["question"] for row in select_original_tuning(cases, labels)}
        dev = await evaluate_production_dev(cases, settings)
        ranked = [row for row in dev["cases"] if row["question"] in original]
        selected = [dict(row, type=labels["structural_types"][labels["case_ids"][row["question"]]]) for row in ranked]
        dev["tuning_cases"] = selected
        dev["tuning_metrics"] = metrics(selected, [row["rankings"]["flashrank"] for row in selected])
        result["dev"] = dev
        write_json(args.output, result)
    if args.cohort in ("holdout", "both"):
        cases, docs = await holdout_inputs(settings)
        async with index_corpus(docs, settings):
            result["holdout"] = await production_rankings(cases, settings)
        write_json(args.output, result)
    if args.write_baseline:
        write_json(BASELINE, baseline_snapshot(result["dev"], settings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cohort", choices=("dev", "holdout", "both"), default="both")
    parser.add_argument("--write-baseline", action="store_true")
    args = parser.parse_args()
    if args.write_baseline and args.cohort == "holdout":
        parser.error("Recording a baseline requires the development cohort")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
