"""Tests for kappa intervals, equivalence labels and cost estimates."""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.costs import SpendCapExceeded, check_cap, estimate, estimate_tokens  # noqa: E402
from src.stats_utils import SESOI_LN_OR, equivalence, kappa_ci, kappa_from_labels  # noqa: E402


def test_kappa_on_the_reported_matrix():
    r = kappa_ci([[29, 7], [37, 26]])
    assert r["n"] == 99 and r["kappa"] == pytest.approx(0.1852, abs=1e-3)
    lo, hi = r["ci_bootstrap"]
    assert 0.0 < lo < 0.06 and 0.32 < hi < 0.36
    assert r["ci_analytic"][0] == pytest.approx(0.030, abs=0.01)
    assert r["ci_cohen1960"][0] == pytest.approx(0.006, abs=0.01)
    assert r["ci_cohen1960"][1] == pytest.approx(0.365, abs=0.01)


def test_kappa_perfect_and_from_labels():
    assert kappa_ci([[10, 0], [0, 10]])["kappa"] == 1.0
    r = kappa_from_labels(["a", "a", "b", None], ["a", "b", "b", "a"], labels=["a", "b"])
    assert r["n"] == 3 and r["confusion"] == [[1, 1], [0, 1]]


@pytest.mark.parametrize("est,se,label", [
    (0.0, 0.01, "equivalent"), (0.05, 0.01, "different but within bounds"), (0.5, 0.05, "different"),
    (0.0, 0.5, "inconclusive"),
])
def test_equivalence_labels(est, se, label):
    assert equivalence(est, se, 0.10)["label"] == label


def test_or_bounds_follow_the_stated_conversion():
    r = equivalence(0.0, 0.05, SESOI_LN_OR, "log")
    assert r["bound_low"] == pytest.approx(0.696, abs=1e-3)
    assert r["bound_high"] == pytest.approx(1.437, abs=1e-3)
    assert r["label"] == "equivalent"


def test_cost_estimate_prices_only_uncached_items():
    cfg = load_config()
    items = [("s" * 35, "u" * 35), ("s" * 35, "u" * 70)]
    e = estimate(items, 1, [1], "claude-haiku-4-5-20251001", cfg, output_tokens_per_call=100)
    assert e.n_uncached == 1 and e.input_tokens == estimate_tokens("s" * 35) + estimate_tokens("u" * 70)
    assert e.usd == pytest.approx((e.input_tokens + 500) / 1e6)
    assert e.usd_batched == pytest.approx(e.usd * 0.5)


def test_unpriced_snapshot_cannot_pass_the_cap():
    cfg = load_config()
    e = estimate([("a", "b")], 0, [0], "no-such-model", cfg, 10)
    assert not e.priced and np.isnan(e.usd)
    with pytest.raises(SpendCapExceeded):
        check_cap(e.usd, 0.0, 2.0, "job")


def test_cap_is_enforced_cumulatively():
    check_cap(1.0, 0.5, 2.0, "job")
    with pytest.raises(SpendCapExceeded):
        check_cap(1.6, 0.5, 2.0, "job")


def test_reweighting_reproduces_the_september_design():
    from src.stats_utils import stratified_weighted_agreement
    strata = ["supported"] * 33 + ["partial"] * 33 + ["unsupported"] * 33
    hand = np.array([True] * 13 + [False] * 20 + [True] * 16 + [False] * 17 + [True] * 7 + [False] * 26)
    adj = np.array([s != "unsupported" for s in strata])
    r = stratified_weighted_agreement(hand, adj, strata, {"supported": 444, "partial": 3522, "unsupported": 6843},
                                      n_boot=200)
    assert r["unweighted"]["kappa"]["estimate"] == pytest.approx(0.185, abs=1e-3)
    w = r["weighted"]
    assert w["share_b"]["estimate"] == pytest.approx(0.367, abs=1e-3)
    assert w["share_a"]["estimate"] == pytest.approx(0.308, abs=1e-3)
    assert w["agreement"]["estimate"] == pytest.approx(0.673, abs=1e-3)
    assert w["kappa"]["estimate"] == pytest.approx(0.272, abs=1e-3)
    lo, hi = w["kappa"]["ci"]
    assert lo < 0.272 < hi


def test_subset_keeps_its_sampling_weights():
    from src.stats_utils import stratified_weighted_agreement
    strata = np.array(["a", "a", "b", "b"])
    hand, adj = np.array([True, False, True, True]), np.array([True, True, False, False])
    r = stratified_weighted_agreement(hand[:3], adj[:3], strata[:3], {"a": 1, "b": 3}, n_boot=50,
                                      sample_shares={"a": 0.5, "b": 0.5})
    assert r["weighted"]["share_a"]["estimate"] == pytest.approx((0.25 / 0.5 * 1 + 0.75 / 0.5 * 1) / (0.5 + 0.5 + 1.5))


def test_wilson_interval():
    from src.stats_utils import wilson_ci
    lo, hi = wilson_ci(7, 40)
    assert lo == pytest.approx(0.0875, abs=1e-3) and hi == pytest.approx(0.3195, abs=1e-3)
    assert all(np.isnan(wilson_ci(0, 0)))
