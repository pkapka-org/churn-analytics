"""Tests for the churn analytics helpers. Run: pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from churn import decile_lift, expected_value_threshold  # noqa: E402


def test_decile_lift_perfect_ranking():
    # if the top scores are exactly the positives, top-decile lift is maximal
    y = pd.Series([1] * 10 + [0] * 90)
    p = np.array([0.9] * 10 + [0.1] * 90)
    assert decile_lift(y, p) == round(1.0 / y.mean(), 2)   # 10x at 10% base rate


def test_decile_lift_random_is_about_one():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.integers(0, 2, size=1000))
    p = rng.random(1000)
    assert 0.7 <= decile_lift(y, p) <= 1.3


def test_ev_threshold_targets_when_savings_positive():
    # clear separation -> threshold lands between the two groups and savings > 0
    y = pd.Series([1] * 50 + [0] * 50)
    p = np.concatenate([np.full(50, 0.8), np.full(50, 0.2)])
    t, val = expected_value_threshold(y, p)
    assert 0.2 < t <= 0.8
    assert val > 0
