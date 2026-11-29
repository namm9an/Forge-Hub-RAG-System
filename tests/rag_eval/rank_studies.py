"""Matched, offline ranking studies on disposable Forge Hub corpus indexes."""

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

# run_eval applies this harness's app import path and offline model setup.
from run_eval import (
    GOLDEN, LABELS, OWNER, SESSION, index_corpus, prepare, public_corpus, settings_for,
    verify_ground_truth, write_json,
)
from app.embeddings import get_model
from app.gating import CrossEncoderReranker, get_reranker
from retrieval_eval import elapsed, fuse, ids, latency, metrics, ranked, trace_retrieval

TINY = "ms-marco-TinyBERT-L-2-v2"
MINILM = "ms-marco-MiniLM-L-12-v2"
BASE_FUSION = (60, 0.6, 0.4)


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def fusion_study(cases, settings, *, old, new, width=100):
    """Use one trace per question so both fusion profiles see identical ranked legs."""
    rankings = {"vector": [], "old_fusion": [], "new_fusion": []}
    for case in cases:
        trace, _ = await trace_retrieval(case["question"], SESSION, OWNER, settings, width)
        rankings["vector"].append(ids(trace["pgvector"]))
        rankings["old_fusion"].append(ids(fuse(trace, width, *old)))
        rankings["new_fusion"].append(ids(fuse(trace, width, *new)))
    return {
        "candidate_width": width,
        "settings": {"old_fusion": old, "new_fusion": new},
        "metrics": {mode: metrics(cases, values) for mode, values in rankings.items()},
        "cases": [
            {**case, "rankings": {name: values[index] for name, values in rankings.items()}}
            for index, case in enumerate(cases)
        ],
    }


def minmax(scores):
    low, high = min(scores.values()), max(scores.values())
    return {key: (value - low) / (high - low) if high > low else 0.0 for key, value in scores.items()}


def blended_order(candidates, reranked, weights):
    if not candidates:
        return {f"blend_{weight:g}": [] for weight in weights}
    fused = minmax({str(row.chunk_id): row.score for row in candidates})
    cross = minmax({str(row.chunk_id): row.rerank_score for row in reranked})
    return {
        f"blend_{weight:g}": sorted(
            fused, key=lambda cid: weight * cross[cid] + (1 - weight) * fused[cid], reverse=True,
        )
        for weight in weights
    }


async def paraphrase_study(cases, settings, *, width=50, blend_weights=(0.25, 0.5, 0.75)):
    """Reuse one neural result per question across the three score blends."""
    cases = [case for case in cases if case["gold_chunk_ids"]]
    reranker = get_reranker(settings.reranker_model, settings.reranker_max_length)
    records = []
    for case in cases:
        question = case["question"]
        trace, timings = await trace_retrieval(question, SESSION, OWNER, settings, width)
        candidates = trace["hybrid"]
        started = perf_counter()
        reranked = await ranked(reranker, question, candidates)
        timings["flashrank"] = elapsed(started)
        ranks = {
            "dense": ids(trace["pgvector"]), "sparse": ids(trace["keyword"]),
            "fused": ids(candidates), "flashrank": ids(reranked),
            **blended_order(candidates, reranked, blend_weights),
        }
        positions = {name: {cid: index for index, cid in enumerate(order, 1)} for name, order in ranks.items()}
        records.append({
            **case, "timings_ms": timings, "rankings": ranks,
            "gold_ranks": {
                cid: {mode: index.get(cid) for mode, index in positions.items()}
                for cid in case["gold_chunk_ids"]
            },
        })
    modes = ("dense", "sparse", "fused", "flashrank", *(f"blend_{weight:g}" for weight in blend_weights))
    return {
        "candidate_width": width,
        "blend_formula": "alpha * minmax(FlashRank) + (1 - alpha) * minmax(RRF)",
        "blend_weights": blend_weights,
        "metrics": {mode: metrics(cases, [rec["rankings"][mode] for rec in records]) for mode in modes},
        "cases": records,
    }


async def model_study(cases, settings, *, width=20, specifications=((TINY, 512), (TINY, 256), (MINILM, 256))):
    """Hold retrieval candidates fixed and measure actual cached FlashRank models."""
    from flashrank import Ranker
    from flashrank.Config import default_cache_dir, model_file_map

    cases = [case for case in cases if case["gold_chunk_ids"]]
    if not cases:
        raise ValueError("Model comparison requires answerable questions")

    fixed, retrieval_times = [], []
    for case in cases:
        trace, timings = await trace_retrieval(case["question"], SESSION, OWNER, settings, width)
        fixed.append(trace["hybrid"])
        retrieval_times.append(timings["hybrid"])

    models = {}
    for model, max_length in specifications:
        key = f"{model}/{max_length}"
        print(f"Measuring {key} over {len(cases)} questions and a {width}-candidate pool", flush=True)
        cached = Path(default_cache_dir) / model / model_file_map[model]
        if not cached.is_file():
            models[key] = {"status": "not cached"}
            continue

        cross_encoder = CrossEncoderReranker(model, max_length)
        installed = await asyncio.to_thread(Ranker, model_name=model, max_length=max_length, log_level="WARNING")
        actual_length = installed.tokenizer.truncation["max_length"]
        if actual_length != max_length:
            raise RuntimeError(f"{model} uses {actual_length} tokens, expected {max_length}")
        cross_encoder._ranker = installed
        cross_encoder._flashrank_checked = True
        warm_index = next(index for index, candidates in enumerate(fixed) if candidates)
        await ranked(cross_encoder, cases[warm_index]["question"], fixed[warm_index])

        rankings, durations = [], []
        for case, candidates in zip(cases, fixed, strict=True):
            start = perf_counter()
            rankings.append(ids(await ranked(cross_encoder, case["question"], candidates)))
            durations.append(elapsed(start))
        models[key] = {
            "status": "measured", "model": model, "actual_max_length": actual_length,
            "metrics": metrics(cases, rankings), "rerank_ms": latency(durations),
            "pipeline_ms": latency([retrieve + rank for retrieve, rank in zip(retrieval_times, durations, strict=True)]),
            "cases": [{**case, "rankings": {"flashrank": ordering}}
                      for case, ordering in zip(cases, rankings, strict=True)],
        }

    return {
        "candidate_width": width, "candidate_counts": [len(row) for row in fixed],
        "retrieval_ms": latency(retrieval_times), "models": models,
    }


def fusion_args(parts):
    k, dense, sparse = int(parts[0]), float(parts[1]), float(parts[2])
    if k <= 0 or any(not math.isfinite(weight) or weight < 0 for weight in (dense, sparse)) or not (dense or sparse):
        raise ValueError("Fusion profile needs positive k and finite nonnegative weights with a positive sum")
    return k, dense, sparse


async def trace_original_refusals(settings, directory):
    from importlib import import_module
    from tempfile import gettempdir
    from app.auth import Principal
    from app.gating import EvidenceEvaluator
    from app.schemas import ChatRequest

    original = Path(gettempdir()) / "forge-rag-eval" / "prepared.json"
    rows = json.loads(original.read_text(encoding="utf-8"))["cases"]
    chat = import_module("app.chat")
    evaluate = EvidenceEvaluator.evaluate
    result = []
    for row in (row for row in rows if row["gold_chunk_ids"] and row["refusal"]):
        decisions = []

        def observed(evaluator, topic, items, threshold=None, **kwargs):
            decision = evaluate(evaluator, topic, items, threshold, **kwargs)
            def peak(field):
                values = [item.get(field) if isinstance(item, dict) else getattr(item, field) for item in items]
                return max((value for value in values if value is not None), default=None)
            decisions.append({"dense": peak("dense_score"), "sparse": peak("sparse_score"),
                              "rerank": peak("rerank_score"), "count": len(items), "refusal": decision[1],
                              "final": kwargs.get("require_all_metrics", True),
                              "threshold": evaluator.default_threshold if threshold is None else threshold})
            return decision

        with patch.object(EvidenceEvaluator, "evaluate", observed):
            prepared = await chat._prepare_evidence(ChatRequest(query=row["question"], session_id=SESSION),
                                                    settings, Principal(user_id=OWNER))
        result.append({"question": row["question"], "refusal": prepared.refusal, "decisions": decisions})
    write_json(directory / "gate_refusals.json", result)


async def run(args):
    from production_eval import development_inputs, holdout_inputs

    settings = settings_for(os.environ.get("FORGE_HUB_TEST_DATABASE_URL", ""))
    output = {"study": args.study, "cohorts": {}}
    for cohort in ("dev", "holdout") if args.cohort == "both" else (args.cohort,):
        if cohort == "dev":
            cases = read_rows(args.dev_fixture)
            if args.original_tuning:
                from corpus import select_original_tuning

                labels = json.loads(args.dev_labels.read_text(encoding="utf-8"))
                cases = select_original_tuning(cases, labels)
                cases = [dict(case, type=labels["structural_types"][labels["case_ids"][case["question"]]])
                         for case in cases]
            cases, docs = await development_inputs(cases, settings, args.dev_labels)
        else:
            cases, docs = await holdout_inputs(settings)

        async with index_corpus(docs, settings):
            if args.study == "fusion":
                if cohort == "dev":
                    await trace_original_refusals(settings, args.output.parent)
                    before = await model_study(cases, settings, specifications=((TINY, 512),))
                    write_json(args.output.parent / "dev_production_before.json", before)
                result = await fusion_study(cases, settings, old=args.old, new=args.new, width=args.width or 100)
            elif args.study == "paraphrase":
                result = await paraphrase_study(cases, settings, width=args.width or 50)
            else:
                result = await model_study(cases, settings)
        output["cohorts"][cohort] = result
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, output)
        print(f"Saved {cohort} results to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, choices=("fusion", "paraphrase", "models"))
    parser.add_argument("--cohort", default="both", choices=("dev", "holdout", "both"))
    parser.add_argument("--dev-fixture", type=Path, default=GOLDEN)
    parser.add_argument("--dev-labels", type=Path, default=LABELS)
    parser.add_argument("--original-tuning", action="store_true")
    parser.add_argument("--width", type=int)
    parser.add_argument("--old", nargs=3, metavar=("K", "DENSE", "SPARSE"))
    parser.add_argument("--new", nargs=3, metavar=("K", "DENSE", "SPARSE"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.study == "fusion":
        if not args.new:
            parser.error("Fusion comparisons require --new K DENSE SPARSE")
        try:
            args.old = fusion_args(args.old) if args.old else BASE_FUSION
            args.new = fusion_args(args.new)
        except ValueError as error:
            parser.error(str(error))
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
