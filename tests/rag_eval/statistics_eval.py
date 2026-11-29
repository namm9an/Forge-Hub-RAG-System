"""Confidence intervals for matched question-level retrieval and generation results."""

from collections import defaultdict
from math import floor, isfinite, sqrt
import random
from statistics import NormalDist


SEED = 20261126
RESAMPLES = 10_000
CONFIDENCE = 0.95
SMALL_N = 10


def _percentile(ordered, probability):
    position = (len(ordered) - 1) * probability
    index = floor(position)
    higher = min(index + 1, len(ordered) - 1)
    return ordered[index] + (ordered[higher] - ordered[index]) * (position - index)


def paired_bootstrap(before, after, *, resamples=RESAMPLES, seed=SEED, confidence=CONFIDENCE):
    """Resample the same questions on both sides and estimate the mean after-minus-before delta."""
    before, after = tuple(before), tuple(after)
    if len(before) != len(after) or any(not isfinite(x) for x in (*before, *after)):
        raise ValueError("Paired samples require equal lengths and finite scores")
    if not 0 < confidence < 1 or resamples < 1:
        raise ValueError("Use a positive resample count and confidence strictly between zero and one")
    n = len(before)
    result = dict(n=n, before=None, after=None, delta=None, ci_low=None, ci_high=None,
                  small_n=n < SMALL_N, resamples=resamples, seed=seed, confidence=confidence)
    if not n:
        return result
    deltas = [right - left for left, right in zip(before, after, strict=True)]
    generator = random.Random(seed)
    estimates = sorted(sum(generator.choices(deltas, k=n)) / n for _ in range(resamples))
    tail = (1 - confidence) / 2
    return dict(result, before=sum(before) / n, after=sum(after) / n, delta=sum(deltas) / n,
                ci_low=_percentile(estimates, tail), ci_high=_percentile(estimates, 1 - tail))


def wilson_interval(successes, total, *, confidence=CONFIDENCE):
    """Estimate a binomial proportion without normal-approximation edge failures."""
    if type(successes) is not int or type(total) is not int or not 0 <= successes <= total:
        raise ValueError("Wilson interval requires integer successes and totals with 0 <= successes <= total")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be strictly between zero and one")
    result = dict(successes=successes, n=total, rate=None, ci_low=None, ci_high=None,
                  confidence=confidence, small_n=total < SMALL_N)
    if not total:
        return result
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * sqrt((proportion * (1 - proportion) + z * z / (4 * total)) / total) / denominator
    return dict(result, rate=proportion, ci_low=0.0 if not successes else max(0.0, center - margin),
                ci_high=1.0 if successes == total else min(1.0, center + margin))


def paired_retrieval(before_cases, after_cases, *, before_config="flashrank", after_config="flashrank",
                     key="question", metric_names=("recall@5", "mrr")):
    """Score actual ranked IDs for the same cases and group by the revised type and category."""
    from retrieval_eval import scores

    def keyed(cases):
        result = {}
        for case in cases:
            case_id = case[key]
            if case_id in result:
                raise ValueError(f"Duplicate case key {case_id!r}")
            result[case_id] = case
        return result

    before, after = keyed(before_cases), keyed(after_cases)
    if set(before) != set(after):
        missing = set(before) - set(after)
        additional = set(after) - set(before)
        raise ValueError(f"Compared case IDs differ by {len(missing)} missing and {len(additional)} additional entries")

    overall = []
    types, categories = defaultdict(list), defaultdict(list)
    for case_id in sorted(before):
        left, right = before[case_id], after[case_id]
        gold_left, gold_right = set(left["gold_chunk_ids"]), set(right["gold_chunk_ids"])
        if bool(gold_left) != bool(gold_right):
            raise ValueError(f"Case {case_id!r} changed answerable status")
        if not gold_left:
            continue
        pair = (scores(left["rankings"][before_config], gold_left),
                scores(right["rankings"][after_config], gold_right))
        overall.append(pair)
        types[right["type"]].append(pair)
        categories[right["category"]].append(pair)

    def intervals(pairs):
        return {name: paired_bootstrap((left[name] for left, _ in pairs), (right[name] for _, right in pairs))
                for name in metric_names}

    return {"overall": intervals(overall),
            "by_type": {name: intervals(pairs) for name, pairs in sorted(types.items())},
            "by_category": {name: intervals(pairs) for name, pairs in sorted(categories.items())}}
