"""Pieces of the training pipeline that can be checked without a full run."""

import numpy as np
import pytest

pytest.importorskip("sklearn")

from valuation import training


def test_calibrated_intervals_reach_their_coverage():
    rng = np.random.default_rng(0)
    log_pred = rng.uniform(12, 14, 20_000)
    waterfront = rng.random(20_000) < 0.05
    noise = np.where(waterfront, 0.5, 0.1 + 0.1 * (log_pred > 13))
    price = np.exp(log_pred + rng.normal(0, noise))
    old, new = slice(None, 10_000), slice(10_000, None)
    interval = training.calibrate(price[old], log_pred[old], waterfront[old])
    inside = training.covered(price[new], log_pred[new], waterfront[new], interval)
    assert inside.mean() == pytest.approx(training.COVERAGE, abs=0.015)
    assert inside[waterfront[new]].mean() == pytest.approx(training.COVERAGE, abs=0.04)
    widths = [b["half_width"] for b in interval["bands"]]
    assert widths[0] < widths[-1] < interval["waterfront_half_width"]


def test_splits_do_not_overlap():
    df = training.load_data()
    assert df["id"].is_unique
    assert set(df["split"]) == {"dev", "holdout"}
    for train, test in training.zip_folds(df):
        assert not set(df["zipcode"].iloc[train]) & set(df["zipcode"].iloc[test])


def test_quality_gates():
    good = {"holdout": {"r2": 0.92, "median_ape": 0.08, "interval_coverage": 0.9}}
    bad = {"holdout": {"r2": 0.5, "median_ape": 0.3, "interval_coverage": 0.5}}
    assert training.check_gates(good) == []
    assert len(training.check_gates(bad)) == 3


def test_metrics():
    m = training.metrics([100, 200], [110, 180])
    assert (m["mae"], m["mean_bias"], m["median_ape"]) == (15, -5, 0.1)
