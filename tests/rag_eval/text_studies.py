"""Compare isolated PDF spacing, heading prefixes, and PostgreSQL text search dictionaries."""

import argparse
import asyncio
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

# Import first to set up offline models and the app import path.
from run_eval import (GOLDEN, LABELS, OWNER, SESSION, index_corpus, prepare, public_corpus,
                      read_json, settings_for, verify_ground_truth, write_json)
from app import retrieval
from app.documents import count_tokens
from app.embeddings import _index_text, get_model
from app.gating import get_reranker
from corpus import EVAL_SCHEMA, normalize
from rank_studies import fusion_args, read_rows
from retrieval_eval import elapsed, ids, latency, metrics, ranked, trace_retrieval
from corpus import select_original_tuning


ARMS = ("spacing", "headings", "simple")
HOLDOUT_MRR_MARGIN = 0.03
DIAGNOSTIC_PAGES = (("howto-sorting.pdf", 4), ("howto-unicode.pdf", 11), ("tutorial.pdf", 156))


def without_headings(documents):
    return [dict(doc, chunks=[dict(row, heading="") for row in doc["chunks"]]) for doc in documents]


def heading_counts(documents, model):
    prefixed = [(row, doc["embedding_tokens"]) for doc in documents for row in doc["chunks"] if row["heading"]]
    clipped = sum(count_tokens(_index_text(row["content"], row["heading"]), model.tokenizer) > cap
                  for row, cap in prefixed)
    return {"prefixed": len(prefixed), "over_embedding_cap_after_prefix": clipped}


def glyphs(text):
    return "".join(character for character in text if not character.isspace())


def remap_spacing(cases, anchors, baseline, changed):
    baseline_chunks = {row["id"]: row for doc in baseline for row in doc["chunks"]}
    changed_chunks = {row["id"]: row for doc in changed for row in doc["chunks"]}
    previous_pages = {(doc["filename"], page): text for doc in baseline for page, text in doc["pages"].items()}
    next_pages = {(doc["filename"], page): text for doc in changed for page, text in doc["pages"].items()}
    candidates = defaultdict(list)
    for row in changed_chunks.values():
        for page in row["page_numbers"]:
            candidates[row["filename"], page].append(row)
    comparable = {key: glyphs(text) == glyphs(next_pages.get(key, "")) for key, text in previous_pages.items()}

    result, misses, unchanged_count = [], [], 0
    for case in cases:
        gold = case["gold_chunk_ids"]
        if not gold:
            result.append(case)
            continue
        evidence = anchors[case["question"]]
        if not evidence:
            raise ValueError("Positive spacing case has no frozen evidence")
        remapped = set()
        missing = []
        for anchor in evidence:
            quote = normalize(anchor["text"])
            originals = [
                baseline_chunks[cid] for cid in gold
                if baseline_chunks[cid]["filename"] == anchor["filename"]
                and (anchor.get("page") is None or anchor["page"] in baseline_chunks[cid]["page_numbers"])
                and quote and quote in normalize(baseline_chunks[cid]["source_content"])
            ]
            if not originals:
                raise ValueError(f"Frozen spacing anchor lacks provenance: {case['question']}")
            intact = {
                row["id"] for row in originals if row["id"] in changed_chunks
                and row["source_content"] == changed_chunks[row["id"]]["source_content"]
                and (anchor.get("page") is None or anchor["page"] in changed_chunks[row["id"]]["page_numbers"])
                and set(row["page_numbers"]) & set(changed_chunks[row["id"]]["page_numbers"])
            }
            if intact:
                remapped.update(intact)
                continue
            matched = set()
            for row in originals:
                for page in ([anchor["page"]] if anchor.get("page") is not None else row["page_numbers"]):
                    key = row["filename"], page
                    page_glyphs = glyphs(previous_pages[key]).casefold()
                    quote_glyphs = glyphs(anchor["text"]).casefold()
                    spacing_only = comparable[key] and page_glyphs.count(quote_glyphs) == 1
                    for candidate in candidates[key]:
                        text = candidate["source_content"]
                        if quote in normalize(text) or (spacing_only and quote_glyphs in glyphs(text).casefold()):
                            matched.add(candidate["id"])
            remapped.update(matched)
            if not matched:
                missing.append({"filename": anchor["filename"], "page": anchor.get("page"), "quote": anchor["text"]})
        if missing:
            misses.append({"question": case["question"], "anchors": missing})
            # The positive remains in metric denominators. Its true ranking is
            # still recorded, and this non-UUID marker cannot match a stored row.
            result.append(dict(case, gold_chunk_ids=["unmapped:" + sha256(case["question"].encode()).hexdigest()],
                               original_gold_chunk_ids=gold))
        else:
            unchanged_count += int(set(gold) == remapped)
            result.append(dict(case, gold_chunk_ids=sorted(remapped), original_gold_chunk_ids=gold))
    return result, {"unmapped": misses, "unchanged_case_ids": unchanged_count}


def space_boundaries(text):
    offsets = set()
    nonspace = 0
    for char in text:
        if char.isspace():
            offsets.add(nonspace)
        else:
            nonspace += 1
    return {offset for offset in offsets if 0 < offset < nonspace}


def spacing_page(previous, changed, filename, page):
    before = previous[filename][page]
    after = changed[filename][page]
    before_glyphs = glyphs(before)
    aligned = before_glyphs == glyphs(after)
    before_positions, after_positions = space_boundaries(before), space_boundaries(after)
    inserted = sorted(after_positions - before_positions) if aligned else []
    deleted = sorted(before_positions - after_positions) if aligned else []

    def review_boundaries(boundaries):
        return [
            {"glyph_offset": offset, "context": before_glyphs[max(0, offset - 24):offset]
             + " | " + before_glyphs[offset:offset + 24]}
            for offset in boundaries
        ]

    return {"filename": filename, "page": page, "before_whitespace_units": len(before.split()),
            "after_whitespace_units": len(after.split()), "glyphs_unchanged": aligned,
            "new_space_boundaries": review_boundaries(inserted), "removed_space_boundaries": review_boundaries(deleted),
            "before": before, "after": after}


def spacing_audit(baseline, changed):
    from random import Random

    before = {doc["filename"]: doc["pages"] for doc in baseline}
    after = {doc["filename"]: doc["pages"] for doc in changed}
    diagnostic = [spacing_page(before, after, *key) for key in DIAGNOSTIC_PAGES]
    pages = sorted((name, page) for name, content in before.items() for page in content.keys() & after[name].keys())
    sample = [spacing_page(before, after, *key) for key in Random(20261126).sample(pages, 20)]
    digest = sha256(json.dumps(sample, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {"control_x_tolerance": 3.0, "variant_x_tolerance": 1.5,
            "diagnostic_pages": diagnostic, "sample_pages": sample, "audit_sha256": digest}


def spacing_review(audit, review=None):
    if not review:
        return {"status": "pending", "reason": "20-page word integrity review required"}
    expected = {(row["filename"], row["page"]) for row in audit["sample_pages"]}
    rows = review["pages"]
    audit_hash = sha256(json.dumps(audit["sample_pages"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if review["audit_sha256"] != audit_hash or audit["audit_sha256"] != audit_hash or len(rows) != len(expected) or (
        {(row["filename"], row["page"]) for row in rows} != expected
    ):
        raise ValueError("Spacing review must cover exactly the 20 pages from the frozen spacing audit")
    if any(not isinstance(row.get("wrongly_split_words"), list) for row in rows):
        raise ValueError("Each audited page needs a list of incorrectly split words, possibly empty")
    rejected = [row for row in rows if row["wrongly_split_words"]]
    return {"status": "fail" if rejected else "pass", "reviewed_pages": len(rows), "pages_with_wrong_splits": rejected}


@contextmanager
def study_fetch():
    original = retrieval.fetch

    async def fetch(query, *args):
        if "'english'" in query:
            if "c.content_tsv" not in query:
                raise RuntimeError("Unexpected full-text configuration request")
            query = query.replace("'english'", "'pg_catalog.simple'")
        return await original(query, *args)

    with patch.object(retrieval, "fetch", fetch):
        yield


async def use_simple_dictionary(pool):
    """Change just the test index expression, while keeping the baseline embeddings."""
    async with pool.acquire() as connection, connection.transaction():
        schema = await connection.fetchval("SELECT current_schema()")
        if not EVAL_SCHEMA.fullmatch(schema or ""):
            raise ValueError("Text search experiments require a disposable Forge Hub schema")
        table = f'"{schema}".chunks'
        await connection.execute(f"ALTER TABLE {table} DROP COLUMN content_tsv")
        await connection.execute(
            f"ALTER TABLE {table} ADD COLUMN content_tsv tsvector GENERATED ALWAYS AS "
            "(to_tsvector('pg_catalog.simple'::regconfig, content)) STORED"
        )
        await connection.execute(f"CREATE INDEX idx_chunks_content_tsv ON {table} USING GIN (content_tsv)")
        await connection.execute(f"ANALYZE {table}")


def raw_chunks(documents):
    return {row["id"]: row["source_content"] for doc in documents for row in doc["chunks"]}


async def measure(cases, settings, width, *, observer=None):
    reranker = get_reranker(settings.reranker_model, settings.reranker_max_length)
    result, stage_samples = [], defaultdict(list)
    with observer if observer is not None else nullcontext():
        for case in cases:
            question = case["question"]
            trace, timings = await trace_retrieval(question, SESSION, OWNER, settings, width)
            start = perf_counter()
            reranked = await ranked(reranker, question, trace["hybrid"])
            timings["flashrank"] = elapsed(start)
            timings["hybrid_plus_flashrank"] = timings["hybrid"] + timings["flashrank"]
            for stage, duration in timings.items():
                stage_samples[stage].append(duration)
            result.append(dict(case, rankings={"vector": ids(trace["pgvector"]), "keyword": ids(trace["keyword"]),
                                               "hybrid": ids(trace["hybrid"]), "flashrank": ids(reranked)}))
    if reranker.backend != "flashrank":
        raise RuntimeError("The text study requires the actual FlashRank model")
    structural = [dict(case, type=case["structural_type"]) for case in cases]
    configs = ("vector", "keyword", "hybrid", "flashrank")
    ranking = {config: [case["rankings"][config] for case in result] for config in configs}
    return {"cases": result, "metrics": {config: metrics(cases, rows) for config, rows in ranking.items()},
            "by_structural_type": {config: metrics(structural, rows)["by_type"] for config, rows in ranking.items()},
            "latency_ms": {stage: latency(samples) for stage, samples in stage_samples.items()},
            "actual_reranker_max_length": reranker._ranker.tokenizer.truncation["max_length"]}


def metrics_shift(before, after, config, metric, *, structure=None):
    if structure is None:
        left, right = (record["metrics"][config]["overall"] for record in (before, after))
    else:
        left, right = (record["by_structural_type"][config].get(structure, {}) for record in (before, after))
    if left.get(metric) is None or right.get(metric) is None:
        return {"n": 0, "before": None, "after": None, "delta": None, "small_n": True}
    if left["n"] != right["n"]:
        raise ValueError("Text study changed the evaluation denominator")
    return {"n": left["n"], "before": left[metric], "after": right[metric], "delta": right[metric] - left[metric],
            "small_n": left["n"] < 10}


def select_development(output, review=None):
    control, arms = output["control"], output["arms"]
    decisions = {}
    if "spacing" in arms:
        arm = arms["spacing"]
        change = metrics_shift(control, arm, "keyword", "recall@5")
        review_result = spacing_review(arm["spacing_audit"], review)
        passed = change["delta"] is not None and change["delta"] > 0 and review_result["status"] == "pass"
        decisions["spacing"] = {"keyword_recall@5": change, "word_integrity": review_result, "selected": passed}
    if "headings" in arms:
        arm = arms["headings"]
        section = metrics_shift(control, arm, "hybrid", "recall@5", structure="section-title-dependent")
        overall = metrics_shift(control, arm, "hybrid", "recall@5")
        passed = (
            section["delta"] is not None and section["delta"] > 0 and overall["delta"] is not None
            and overall["delta"] >= 0
        )
        decisions["headings"] = {"section_hybrid_recall@5": section, "overall_hybrid_recall@5": overall,
                                 "section_hybrid_mrr": metrics_shift(
                                     control, arm, "hybrid", "mrr", structure="section-title-dependent"),
                                 "overall_hybrid_mrr": metrics_shift(control, arm, "hybrid", "mrr"), "selected": passed}
    if "simple" in arms:
        arm = arms["simple"]
        code = metrics_shift(control, arm, "keyword", "recall@5", structure="code/config")
        prose = metrics_shift(control, arm, "keyword", "recall@5", structure="prose")
        passed = code["delta"] is not None and code["delta"] > 0 and prose["delta"] is not None and prose["delta"] >= -0.03
        decisions["simple"] = {"code_keyword_recall@5": code, "prose_keyword_recall@5": prose, "selected": passed}
    selected = [arm for arm, decision in decisions.items() if decision["selected"]]
    return {"selected_arms": selected, "decisions": decisions}


def dev_input():
    rows, labels = read_rows(GOLDEN), read_json(LABELS)
    digest = sha256(GOLDEN.read_bytes()).hexdigest()
    if digest != labels["golden_sha256"]:
        raise ValueError("Development fixture digest changed")
    cases = [
        dict(row, structural_type=labels["structural_types"][labels["case_ids"][row["question"]]])
        for row in select_original_tuning(rows, labels)
    ]
    return public_corpus(), cases, labels["anchors"], digest


def holdout_input(docs):
    import holdout

    rows = holdout.verify_holdout(holdout.load_holdout(), docs)
    labels = read_json(holdout.LABELS)
    raw = raw_chunks(docs)
    cases = [dict(row, structural_type=row["type"]) for row in rows]
    anchors = {
        row["question"]: [{"filename": labels[row["question"]]["filename"], "page": labels[row["question"]]["page"],
                           "text": raw[row["gold_chunk_ids"][0]][start:end]}
                          for start, end, _ in labels[row["question"]]["evidence_spans"]]
        for row in rows if row["gold_chunk_ids"]
    }
    return cases, anchors, sha256(holdout.HOLDOUT.read_bytes()).hexdigest()


async def run(args):
    settings = settings_for(args.database_url).model_copy(update={"reranker_max_length": 512})
    if args.rrf:
        k, dense, sparse = fusion_args(args.rrf)
        settings = settings.model_copy(update={"rrf_k": k, "dense_weight": dense, "sparse_weight": sparse})
    width = args.width or max(settings.top_k_results * 3, 20)
    profile = {"candidate_width": width, "rrf_k": settings.rrf_k, "dense_weight": settings.dense_weight,
               "sparse_weight": settings.sparse_weight, "embedding_model": settings.embedding_model,
               "reranker_model": settings.reranker_model, "chunk_tokens": settings.chunk_size_tokens,
               "overlap_tokens": settings.chunk_overlap_tokens}
    review = read_json(args.spacing_review) if args.spacing_review else None
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.cohort == "dev":
        paths, cases, anchors, digest = dev_input()
        selected = args.arm or ARMS
        selection = None
    else:
        import holdout

        development = read_json(args.dev_selection)
        if development["cohort"] != "dev" or "selection" not in development or development["profile"] != profile:
            raise ValueError("Holdout requires a saved development study with the same retrieval profile")
        selection = select_development(development, review)
        selected = selection["selected_arms"]
        if development.get("selection") and review is None and development["selection"] != selection:
            raise ValueError("Development acceptance results changed")
        paths = holdout.public_holdout_corpus() if selected else []
        if not selected:
            write_json(args.output, {"cohort": "holdout", "status": "no development arm selected",
                                     "profile": profile, "dev_selection": selection})
            return

    docs = await asyncio.to_thread(prepare, paths, settings.model_copy(update={"pdf_x_tolerance": 3.0}))
    if args.cohort == "holdout":
        cases, anchors, digest = holdout_input(docs)
    verify_ground_truth(cases, docs)
    output = {"cohort": args.cohort, "golden_sha256": digest, "profile": profile, "arms": {}}
    if selection:
        output["dev_selection"] = selection
        output["dev_report_sha256"] = sha256(args.dev_selection.read_bytes()).hexdigest()
    async with index_corpus(without_headings(docs), settings) as pool:
        output["control"] = await measure(cases, settings, width)
        if args.cohort == "holdout" and (
            output["control"]["actual_reranker_max_length"] != development["control"]["actual_reranker_max_length"]
        ):
            raise ValueError("FlashRank sequence length changed after development selection")
        write_json(args.output, output)
        if "simple" in selected:
            await use_simple_dictionary(pool)
            output["arms"]["simple"] = await measure(cases, settings, width, observer=study_fetch())
            write_json(args.output, output)
    if "spacing" in selected:
        spaced = await asyncio.to_thread(prepare, paths, settings.model_copy(update={"pdf_x_tolerance": 1.5}))
        remapped, mapping = remap_spacing(cases, anchors, docs, spaced)
        async with index_corpus(without_headings(spaced), settings):
            arm = await measure(remapped, settings, width)
        arm["evidence_mapping"] = mapping
        if args.cohort == "dev":
            arm["spacing_audit"] = spacing_audit(docs, spaced)
        output["arms"]["spacing"] = arm
        write_json(args.output, output)
    if "headings" in selected:
        async with index_corpus(docs, settings):
            arm = await measure(cases, settings, width)
        arm["heading_counts"] = heading_counts(docs, get_model(settings))
        output["arms"]["headings"] = arm
    if args.cohort == "dev":
        output["selection"] = select_development(output, review)
    else:
        for key, arm in output["arms"].items():
            change = metrics_shift(output["control"], arm, "flashrank", "mrr")
            arm["holdout_confirmation"] = {
                "flashrank_mrr": change, "maximum_mrr_drop": HOLDOUT_MRR_MARGIN,
                "confirmed": change["delta"] is not None and change["delta"] >= -HOLDOUT_MRR_MARGIN,
            }
    write_json(args.output, output)


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("dev", "holdout"), required=True)
    parser.add_argument("--database-url", default=os.environ.get("FORGE_HUB_TEST_DATABASE_URL", ""))
    parser.add_argument("--arm", nargs="+", choices=ARMS)
    parser.add_argument("--rrf", nargs=3, metavar=("K", "DENSE", "SPARSE"))
    parser.add_argument("--width", type=int)
    parser.add_argument("--dev-selection", type=Path, help="Freeze candidate selection from a completed dev report")
    parser.add_argument("--spacing-review", type=Path, help="Per-page human review keyed by the spacing audit SHA-256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cohort == "holdout" and (not args.dev_selection or args.arm):
        parser.error("Holdout must use the saved dev selection without manual arm overrides")
    if args.width is not None and not 5 <= args.width <= 100:
        parser.error("Candidate width must be between five and one hundred")
    if args.dev_selection and args.dev_selection.resolve() == args.output.resolve():
        parser.error("Write holdout results to a separate file")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
