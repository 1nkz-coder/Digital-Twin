"""Checks of the statistical helpers used in the evaluation."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pvt_twin import twin, evaluation as E  # noqa: E402


def test_delong_identical_scores():
    rng = np.random.default_rng(0); y = rng.random(400) < 0.3; s = rng.random(400) + y
    r = E.delong(y, s, s.copy())
    assert abs(r["auc1"] - r["auc2"]) < 1e-9 and r["p"] == 1.0


def test_delong_detects_better_score():
    rng = np.random.default_rng(1); y = rng.random(2000) < 0.3
    good = rng.normal(0, 1, 2000) + 2 * y; bad = rng.normal(0, 1, 2000) + 0.3 * y
    assert E.delong(y, good, bad)["p"] < 1e-6


def test_mcnemar_and_holm():
    a = np.array([True] * 20 + [False] * 5); b = np.array([False] * 15 + [True] * 10)
    n10, n01, p = twin.mcnemar(a, b); assert (n10, n01) == (15, 5) and 0.02 < p < 0.05
    adj = twin.holm([0.01, 0.04, 0.03]); assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_run_length_resets_between_blocks():
    m = np.array([1, 1, 1, 1, 1], bool); g = np.array([0, 0, 1, 1, 1])
    assert list(twin.run_length(m, g)) == [1, 2, 1, 2, 3]
