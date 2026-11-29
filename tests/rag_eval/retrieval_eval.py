"""Retrieval experiments over an isolated Forge Hub PostgreSQL corpus."""

import asyncio
from collections import Counter, defaultdict
import json
from math import log2
from pathlib import Path
import random
from statistics import mean, median, quantiles
from time import perf_counter
from unittest.mock import patch
from uuid import UUID

from app import retrieval
from app.embeddings import run_reranking
from app.gating import CrossEncoderReranker, NeuralRerankUnavailable, get_reranker


CONFIGS = ("vector", "keyword", "hybrid", "flashrank")
MODEL_NAMES = (
    "ms-marco-TinyBERT-L-2-v2", "ms-marco-MiniLM-L-12-v2", "ms-marco-MultiBERT-L-12",
)
BASE_CANDIDATES = 100
HNSW_INDEX = "idx_embeddings_vector_cosine"


def ids(rows):
    return [str(row["chunk_id"] if isinstance(row, dict) else row.chunk_id) for row in rows]


def elapsed(start):
    return (perf_counter() - start) * 1000


def latency(samples):
    return {
        "n": len(samples),
        "p50": median(samples) if samples else None,
        "p95": quantiles(samples, n=100, method="inclusive")[94] if len(samples) > 1 else (
            samples[0] if samples else None
        ),
    }


def scores(ranking, gold):
    positions = [i for i, cid in enumerate(dict.fromkeys(ranking), 1) if cid in gold]
    ideal = sum(1 / log2(i + 1) for i in range(1, min(len(gold), 10) + 1))
    return {
        **{f"recall@{k}": sum(i <= k for i in positions) / len(gold) for k in (5, 20, 50)},
        "mrr": 1 / positions[0] if positions else 0.0,
        "ndcg@10": sum(1 / log2(i + 1) for i in positions if i <= 10) / ideal,
    }


def metrics(cases, rankings):
    names = list(scores([], {"placeholder"}))
    groups = {"type": defaultdict(list), "category": defaultdict(list)}
    all_scores = []
    for case, ranking in zip(cases, rankings, strict=True):
        value = scores(ranking, set(case["gold_chunk_ids"])) if case["gold_chunk_ids"] else None
        for field, collection in groups.items():
            collection[case[field]].append(value)
        all_scores.append(value)

    def summary(values):
        positive = [value for value in values if value is not None]
        return {"n": len(positive), "total": len(values), **{
            name: mean(value[name] for value in positive) if positive else None for name in names
        }}

    return {
        "overall": summary(all_scores),
        **{f"by_{field}": {key: summary(values) for key, values in sorted(collection.items())}
           for field, collection in groups.items()},
    }


async def ranked(reranker, query, candidates):
    return await run_reranking(reranker.rerank, query=query, candidates=candidates, require_neural=True)


async def trace_retrieval(query, session_id, user_id, settings, width=BASE_CANDIDATES):
    trace = {}
    timing = {}

    def observe(name, operation):
        async def observed(*args, **kwargs):
            start = perf_counter()
            result = await operation(*args, **kwargs)
            timing[name] = elapsed(start)
            trace[name] = result
            if name == "pgvector":
                trace["query_vector"] = args[0]
            return result
        return observed

    original_fuse = retrieval.compute_rrf_fusion

    def fuse(*args, **kwargs):
        start = perf_counter()
        result = original_fuse(*args, **kwargs)
        timing["fusion"] = elapsed(start)
        return result

    with patch.multiple(
        retrieval, embed_query=observe("embed", retrieval.embed_query),
        _dense_search=observe("pgvector", retrieval._dense_search),
        _sparse_search=observe("keyword", retrieval._sparse_search), compute_rrf_fusion=fuse,
    ):
        start = perf_counter()
        trace["hybrid"] = await retrieval.retrieve_candidates(
            query, session_id, settings, width, user_id=user_id,
        )
        timing["hybrid"] = elapsed(start)
    return trace, timing


def fuse(trace, width, k, dense_weight, sparse_weight):
    return retrieval.compute_rrf_fusion(
        trace["pgvector"], trace["keyword"], k=k, dense_weight=dense_weight,
        sparse_weight=sparse_weight, top_k=width,
    )


def rank_flips(cases):
    into = out = event_into = event_out = 0
    dropped = []
    for case in cases:
        if not case["gold_chunk_ids"]:
            continue
        gold = set(case["gold_chunk_ids"])
        before, after = (case["rankings"][mode] for mode in ("hybrid", "flashrank"))
        initial, final = gold.intersection(before[:5]), gold.intersection(after[:5])
        into += len(final - initial)
        out += len(initial - final)
        event_into += not initial and bool(final)
        event_out += bool(initial) and not final
        for chunk_id in sorted(initial - final):
            dropped.append({
                "question": case["question"], "chunk_id": chunk_id, "type": case["type"],
                "hybrid_rank": before.index(chunk_id) + 1, "flashrank_rank": after.index(chunk_id) + 1,
            })
    return {
        "gold_chunks_moved_in": into, "gold_chunks_moved_out": out,
        "queries_gaining_first_hit": event_into, "queries_losing_all_hits": event_out,
        "worst_moved_out": sorted(dropped, key=lambda row: (
            row["hybrid_rank"] - row["flashrank_rank"], row["hybrid_rank"], row["question"],
        ))[:10],
    }


async def rerank_grid(cases, traces, settings, session_id, user_id, reranker):
    from flashrank import Ranker
    from flashrank.Config import default_cache_dir, model_file_map

    async def measure(ranker, width):
        if width == BASE_CANDIDATES and ranker is reranker:
            result = [case["rankings"]["flashrank"] for case in cases]
            timings = [case["timings_ms"]["flashrank"] for case in cases]
            total = [case["timings_ms"]["hybrid_plus_flashrank"] for case in cases]
            return {"metrics": metrics(cases, result), "rerank_ms": latency(timings), "pipeline_ms": latency(total)}
        result, timings, total = [], [], []
        for case, trace in zip(cases, traces, strict=True):
            started = perf_counter()
            if width == BASE_CANDIDATES:
                candidates = trace["hybrid"]
                hybrid_ms = case["timings_ms"]["hybrid"]
            else:
                dense, sparse = await asyncio.gather(
                    retrieval._dense_search(trace["query_vector"], session_id, width, user_id=user_id),
                    retrieval._sparse_search(case["question"], session_id, width, user_id=user_id),
                )
                candidates = fuse({"pgvector": dense, "keyword": sparse}, width, settings.rrf_k,
                                  settings.dense_weight, settings.sparse_weight)
                hybrid_ms = elapsed(started) + case["timings_ms"]["embed"]
            start = perf_counter()
            result.append(ids(await ranked(ranker, case["question"], candidates)))
            timings.append(elapsed(start))
            total.append(hybrid_ms + timings[-1])
        return {"metrics": metrics(cases, result), "rerank_ms": latency(timings), "pipeline_ms": latency(total)}

    async def compare(model, length):
        # Only open cached public models so this experiment remains offline.
        expected = Path(default_cache_dir) / model / model_file_map[model]
        if not expected.is_file():
            return {"status": "not cached"}
        ranker = CrossEncoderReranker(model)
        try:
            ranker._ranker = await asyncio.to_thread(Ranker, model_name=model, max_length=length)
        except Exception as error:
            return {"status": "unavailable", "error_type": type(error).__name__}
        ranker._flashrank_checked = True
        try:
            warm = traces[0]["hybrid"][:1]
            if warm:
                await ranked(ranker, cases[0]["question"], warm)
            return await measure(ranker, BASE_CANDIDATES)
        except NeuralRerankUnavailable as error:
            return {"status": "unavailable", "error_type": type(error).__name__}

    base = await measure(reranker, BASE_CANDIDATES)
    lengths = {"512": base}
    for length in (128, 256):
        print(f"FlashRank max_length={length}", flush=True)
        lengths[str(length)] = await compare(settings.reranker_model, length)
    pools = {"100": base}
    for width in (20, 50):
        print(f"FlashRank candidate pool={width}", flush=True)
        pools[str(width)] = await measure(reranker, width)
    models = {settings.reranker_model: base}
    for name in dict.fromkeys(MODEL_NAMES):
        if name not in models:
            print(f"FlashRank model={name}", flush=True)
            models[name] = await compare(name, 512)

    query = next((case["question"] for case in cases if case["gold_chunk_ids"]), cases[0]["question"])
    orders = []
    for _ in range(5):
        candidates = await retrieval.retrieve_candidates(
            query, session_id, settings, BASE_CANDIDATES, user_id=user_id,
        )
        orders.append(ids(await ranked(reranker, query, candidates)))
    return {"max_length": lengths, "candidate_pool": pools, "models": models,
            "flips": rank_flips(cases), "determinism": {
                "repeats": len(orders), "identical": all(order == orders[0] for order in orders),
                "question": query, "distinct_rankings": len({tuple(order) for order in orders}),
            }}


async def dense_probe(connection, vector, session_id, user_id, *, explain=False, document_id=None):
    plans = []

    async def fetch(query, *args):
        if document_id is not None:
            prefix, found, suffix = query.partition("ORDER BY")
            assert found, "dense query no longer exposes its ranking clause"
            query = f"{prefix} AND d.id = $5\n{found}{suffix}"
            args = (*args, document_id)
        if explain:
            plan = await connection.fetchval("EXPLAIN (FORMAT JSON) " + query, *args)
            plans.append(json.dumps(plan) if not isinstance(plan, str) else plan)
        return [dict(row) for row in await connection.fetch(query, *args)]

    with patch.object(retrieval, "fetch", fetch):
        start = perf_counter()
        rows = await retrieval._dense_search(vector, session_id, 10, user_id=user_id)
        return rows, elapsed(start), plans[0] if plans else None


async def plan_mode(connection, mode, ef_search=40):
    mode_settings = {
        "normal": {"enable_seqscan": "on", "enable_sort": "on", "enable_indexscan": "on",
                   "enable_bitmapscan": "on", "enable_indexonlyscan": "on"},
        "hnsw": {"enable_seqscan": "off", "enable_sort": "off", "enable_indexscan": "on",
                 "enable_bitmapscan": "off", "enable_indexonlyscan": "on"},
        "exact": {"enable_seqscan": "on", "enable_sort": "on", "enable_indexscan": "off",
                  "enable_bitmapscan": "off", "enable_indexonlyscan": "off"},
    }
    for name, value in {**mode_settings[mode], "hnsw.ef_search": str(ef_search),
                        "plan_cache_mode": "force_custom_plan", "jit": "off"}.items():
        await connection.execute("SELECT set_config($1, $2, true)", name, value)


async def pgvector_grid(pool, cases, traces, session_id, user_id):
    sample = random.Random(188).sample(list(zip(cases, traces, strict=True)), min(len(cases), 100))
    vectors = [trace["query_vector"] for _, trace in sample]
    sweep = []
    async with pool.acquire() as connection, connection.transaction(readonly=True):
        schema = await connection.fetchval("SELECT current_schema()")
        if not schema or not schema.startswith("forge_hub_eval_"):
            raise RuntimeError("Run pgvector plans only in a Forge Hub evaluation schema")
        await plan_mode(connection, "normal")
        _, _, natural_plan = await dense_probe(connection, vectors[0], session_id, user_id, explain=True)
        await plan_mode(connection, "exact")
        exact, exact_timing = [], []
        for index, vector in enumerate(vectors):
            rows, ms, plan = await dense_probe(connection, vector, session_id, user_id, explain=not index)
            if not index and HNSW_INDEX in plan:
                raise RuntimeError("Exact comparison did not disable HNSW")
            exact.append(set(ids(rows)))
            if index:
                exact_timing.append(ms)
        for ef in (10, 20, 40, 80, 160, 320):
            await plan_mode(connection, "hnsw", ef)
            overlaps, timings = [], []
            for index, (vector, gold) in enumerate(zip(vectors, exact, strict=True)):
                rows, ms, plan = await dense_probe(connection, vector, session_id, user_id, explain=not index)
                if not index and HNSW_INDEX not in plan:
                    break
                if gold:
                    overlaps.append(len(gold.intersection(ids(rows))) / len(gold))
                if index:
                    timings.append(ms)
            sweep.append({"ef_search": ef, "hnsw_plan": bool(overlaps), "n": len(overlaps),
                          "overlap@10": mean(overlaps) if overlaps else None, "latency_ms": latency(timings)})

        await plan_mode(connection, "normal")
        gold_ids = {UUID(cid) for case, _ in sample for cid in case["gold_chunk_ids"]}
        docs = await connection.fetch(
            "SELECT c.id, c.document_id FROM chunks c JOIN documents d ON d.id=c.document_id "
            "JOIN sessions s ON s.session_id=d.session_id WHERE c.id=ANY($1::uuid[]) "
            "AND d.session_id=$2 AND s.user_id=$3", list(gold_ids), session_id, user_id,
        )
        docs_by_chunk = {str(row["id"]): row["document_id"] for row in docs}
        filtered = []
        for case, trace in sample:
            gold = set(case["gold_chunk_ids"])
            doc = next((docs_by_chunk[cid] for cid in sorted(gold) if cid in docs_by_chunk), None)
            if doc is None:
                continue
            local_gold = {cid for cid in gold if docs_by_chunk.get(cid) == doc}
            rows, ms, _ = await dense_probe(connection, trace["query_vector"], session_id, user_id, document_id=doc)
            assert all(row["document_id"] == doc for row in rows), "metadata filter returned a different document"
            filtered.append({"question": case["question"], "hits": len(rows), "ms": ms,
                             "filtered_recall@10": len(local_gold.intersection(ids(rows))) / len(local_gold),
                             "unfiltered_recall@10": len(local_gold.intersection(ids(trace["pgvector"])[:10])) / len(local_gold)})
    eligible = [value for value in sweep if value["overlap@10"] is not None and value["overlap@10"] >= 0.95
                and value["latency_ms"]["p50"] is not None]
    return {
        "queries": len(sample), "queries_with_ten_exact_matches": sum(len(row) == 10 for row in exact),
        "natural_plan_uses_hnsw": HNSW_INDEX in natural_plan, "exact_latency_ms": latency(exact_timing),
        "sweep": sweep, "cheapest_95": min(eligible, key=lambda row: row["latency_ms"]["p50"], default=None),
    }, {
        "queries": len(filtered), "empty": sum(not row["hits"] for row in filtered),
        "degraded": sum(row["filtered_recall@10"] < row["unfiltered_recall@10"] for row in filtered),
        "filtered_recall@10": mean(row["filtered_recall@10"] for row in filtered) if filtered else None,
        "unfiltered_recall@10": mean(row["unfiltered_recall@10"] for row in filtered) if filtered else None,
        "latency_ms": latency([row["ms"] for row in filtered]),
    }


async def evaluate_retrieval(questions, *, session_id, user_id, settings, pool=None,
                             sweeps=True, ann=True, reranker=None, checkpoint=None):
    if not questions:
        raise ValueError("At least one golden question is required")
    reranker = reranker or get_reranker(settings.reranker_model, settings.reranker_max_length)
    cases, traces, timings = [], [], defaultdict(list)
    for index, case in enumerate(questions, start=1):
        trace, stages = await trace_retrieval(case["question"], session_id, user_id, settings)
        start = perf_counter()
        result = await ranked(reranker, case["question"], trace["hybrid"])
        stages["flashrank"] = elapsed(start)
        stages["hybrid_plus_flashrank"] = stages["hybrid"] + stages["flashrank"]
        for name, ms in stages.items():
            timings[name].append(ms)
        cases.append({**case, "rankings": {
            "vector": ids(trace["pgvector"]), "keyword": ids(trace["keyword"]),
            "hybrid": ids(trace["hybrid"]), "flashrank": ids(result),
        }, "timings_ms": stages})
        traces.append(trace)
        if index % 25 == 0 or index == len(questions):
            print(f"Retrieval {index}/{len(questions)}", flush=True)

    report = {
        "candidate_pool": BASE_CANDIDATES, "cases": cases,
        "metrics": {mode: metrics(cases, [case["rankings"][mode] for case in cases]) for mode in CONFIGS},
        "latency_ms": {name: latency(values) for name, values in timings.items()},
        "ranking_depth": {mode: dict(sorted(Counter(len(case["rankings"][mode]) for case in cases).items()))
                          for mode in CONFIGS},
    }
    if checkpoint:
        checkpoint(report)
    if ann and pool is not None:
        report["ann"], report["metadata_filter"] = await pgvector_grid(pool, cases, traces, session_id, user_id)
        if checkpoint:
            checkpoint(report)
    if sweeps:
        weights = tuple(dict.fromkeys(((settings.dense_weight, settings.sparse_weight),
                                       (0.4, 0.6), (0.5, 0.5), (0.8, 0.2))))
        report["rrf"] = [{"k": k, "dense_weight": dense, "sparse_weight": sparse,
                          "metrics": metrics(cases, [ids(fuse(trace, BASE_CANDIDATES, k, dense, sparse))
                                                     for trace in traces])}
                         for k in (20, 60, 100) for dense, sparse in weights]
        if checkpoint:
            checkpoint(report)
        report["flashrank"] = await rerank_grid(cases, traces, settings, session_id, user_id, reranker)
    return report
