"""Regression gate for the measured MPNet, PostgreSQL and FlashRank baseline."""

import os

import pytest

from production_eval import baseline_snapshot, evaluate_production_dev
from run_eval import BASELINE, GOLDEN, LABELS, load_golden, read_json, settings_for


@pytest.mark.asyncio
async def test_golden_flashrank_baseline():
    if not all(path.is_file() for path in (GOLDEN, LABELS, BASELINE)):
        pytest.skip("local eval data not present")
    target = os.environ.get("FORGE_HUB_TEST_DATABASE_URL")
    if not target:
        pytest.skip("Set the isolated loopback FORGE_HUB_TEST_DATABASE_URL for real-model regression")
    baseline = read_json(BASELINE)
    settings = settings_for(target)
    current = baseline_snapshot(await evaluate_production_dev(load_golden(), settings), settings)
    for key in ("golden_sha256", "golden_labels_sha256", "corpus_sha256", "ranking", "answerable_questions"):
        assert current[key] == baseline[key], f"The reference {key} changed; evaluate and record a new baseline explicitly"
    for metric in ("recall@5", "mrr"):
        assert current[metric] >= baseline[metric], f"{metric} regressed: {current[metric]:.6f} < {baseline[metric]:.6f}"
