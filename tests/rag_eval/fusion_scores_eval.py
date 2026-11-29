"""Compare rank fusion and score fusion using matched production retrieval legs."""

import argparse
import asyncio
import os
from collections import Counter
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist, stdev

from run_eval import GOLDEN, LABELS, OWNER, SESSION, index_corpus, load_golden, read_json, settings_for, write_json
from app.gating import get_reranker
from corpus import count_unmapped_misses
from production_eval import development_inputs, holdout_inputs
from retrieval_eval import ids, metrics, ranked, scores, trace_retrieval
from statistics_eval import paired_bootstrap
from corpus import select_original_tuning


WEIGHTS = (0.2, 0.4, 0.6, 0.8)


def normalized_leg(rows, score_field, *, include_zero=False):
    values = {str(row["chunk_id"]): float(row[score_field]) for row in rows}
    if not values:
        return {}
    low = min(0.0, min(values.values())) if include_zero else min(values.values())
    high = max(values.values())
    return {key: (value - low) / (high - low) if high > low else 0.0 for key, value in values.items()}


def convex_scores(trace, *, dense_weight):
    dense = normalized_leg(trace["pgvector"], "dense_score")
    # A lexical non-match has a known score of zero, including for short result lists.
    sparse = normalized_leg(trace["keyword"], "sparse_score", include_zero=True)
    return sorted(dense.keys() | sparse.keys(), key=lambda cid: (
        -(dense_weight * dense.get(cid, 0.0) + (1 - dense_weight) * sparse.get(cid, 0.0)), cid,
    ))


def power_estimate(before, after, effects=(0.05, 0.03)):
    """Question-level two-sided alpha=.05, 80%-power normal approximation."""
    differences = [right - left for left, right in zip(before, after, strict=True)]
    n = len(differences)
    if n < 2:
        return {"n": n, "paired_sd": None, "mde": None, "needed": None}
    sd = stdev(differences)
    critical = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.8)
    return {"n": n, "paired_sd": sd, "mde": critical * sd / sqrt(n),
            "needed": {str(effect): ceil((critical * sd / effect) ** 2) for effect in effects}}


def summarize(records, unmapped, modes):
    measurements = {mode: metrics(records, [row["rankings"][mode] for row in records]) for mode in modes}
    count_unmapped_misses(measurements, unmapped, [row["question"] for row in unmapped])
    return measurements


def paired_effects(records, before, after, *, unmapped_count=0):
    before_scores, after_scores = [], []
    for row in records:
        gold = set(row["gold_chunk_ids"])
        if gold:
            before_scores.append(scores(row["rankings"][before], gold))
            after_scores.append(scores(row["rankings"][after], gold))
    differences = {}
    for name in ("recall@5", "mrr"):
        left = [row[name] for row in before_scores] + [0.0] * unmapped_count
        right = [row[name] for row in after_scores] + [0.0] * unmapped_count
        differences[name] = {"interval": paired_bootstrap(left, right), "power": power_estimate(left, right)}
    return differences


async def ranking_study(cases, settings, *, weights, width):
    records = []
    reranker = get_reranker(settings.reranker_model, settings.reranker_max_length)
    for index, case in enumerate(cases, 1):
        question = case["question"]
        trace, _ = await trace_retrieval(question, SESSION, OWNER, settings, width)
        rankings = {"dense": ids(trace["pgvector"]), "sparse": ids(trace["keyword"]), "rrf": ids(trace["hybrid"])}
        rankings.update({f"score_{weight:g}": convex_scores(trace, dense_weight=weight)[:width] for weight in weights})
        if case["category"] == "paraphrase":
            trace50, _ = await trace_retrieval(question, SESSION, OWNER, settings, 50)
            fused = trace50["hybrid"][:50]
            stages = {"dense": ids(trace50["pgvector"]), "sparse": ids(trace50["keyword"]), "fused": ids(fused),
                      "reranked": ids(await ranked(reranker, question, fused))}
            gold = case["gold_chunk_ids"]
            gold_positions = {mode: {cid: order.index(cid) + 1 if cid in order else None for cid in gold}
                              for mode, order in stages.items()}
        else:
            gold_positions = None
        records.append({**case, "rankings": rankings, "diagnostic_gold_ranks": gold_positions})
        if index % 25 == 0 or index == len(cases):
            print(f"Score fusion {index}/{len(cases)}", flush=True)
    return records


def rank_flips(records):
    outcomes = Counter()
    for row in records:
        positions = row["diagnostic_gold_ranks"]
        if not positions:
            continue
        outcomes["questions"] += 1
        fused = min((rank for rank in positions["fused"].values() if rank), default=51)
        reranked = min((rank for rank in positions["reranked"].values() if rank), default=51)
        outcomes["no_gold_fused_top_50"] += fused > 50
        outcomes["lost_first_gold_from_top_5"] += fused <= 5 < reranked
        outcomes["gained_first_gold_in_top_5"] += reranked <= 5 < fused
    return dict(outcomes)


async def run(output):
    settings = settings_for(os.environ.get("FORGE_HUB_TEST_DATABASE_URL", ""))
    width = settings.reranker_candidate_pool
    result = {"candidate_width": width, "max_length": settings.reranker_max_length,
              "rrf": {"k": settings.rrf_k, "dense_weight": settings.dense_weight, "sparse_weight": settings.sparse_weight}}
    labels = read_json(LABELS)
    dev = select_original_tuning(load_golden(), labels)
    dev = [dict(row, type=labels["structural_types"][labels["case_ids"][row["question"]]]) for row in dev]
    selected = None
    for name, original, loader in (("dev", dev, lambda: development_inputs(dev, settings)),
                                  ("holdout", load_golden(Path(__file__).with_name("holdout.jsonl")),
                                   lambda: holdout_inputs(settings))):
        cases, docs = await loader()
        weights = WEIGHTS if name == "dev" else (selected,)
        async with index_corpus(docs, settings):
            records = await ranking_study(cases, settings, weights=weights, width=width)
        represented = {row["question"] for row in records}
        unmapped = [row for row in original if row["gold_chunk_ids"] and row["question"] not in represented]
        mode_weights = {f"score_{weight:g}": weight for weight in weights}
        modes = ("dense", "sparse", "rrf", *mode_weights)
        summary = summarize(records, unmapped, modes)
        if name == "dev":
            winner = max(mode_weights, key=lambda mode: (summary[mode]["overall"]["mrr"],
                                                         summary[mode]["overall"]["recall@5"]))
            selected = mode_weights[winner]
            result["dev_selected_dense_weight"] = selected
        mode = f"score_{selected:g}"
        result[name] = {"metrics": summary, "unmapped": unmapped, "records": records,
                        "rrf_to_selected": paired_effects(records, "rrf", mode, unmapped_count=len(unmapped)),
                        "paraphrase_stage_flips": rank_flips(records)}
        write_json(output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.output))


if __name__ == "__main__":
    main()
