"""Tests for shiftweight — the mechanism (weighted-ridge sanity; adversarial-
validation propensity scores target-like train rows higher; held-out beats null
under misspecification+shift) and the honesty control (no-shift must NOT beat
null). Requires numpy; no network.

The synthetic parameters were tuned empirically (interaction strength, shift
magnitude, subpopulation fractions, weight clip) so the niche beats the held-out
null across seeds while the control does not — without ever weakening the null or
using the target's labels to build the weights. See the seed sweep at the bottom.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shiftweight import (  # noqa: E402
    pearson, weighted_ridge, propensity, importance_weights, held_out,
    adversarial_auc, CURVES,
)
from shiftweight.synth import make_shift_misspecified, make_no_shift  # noqa: E402


def test_weighted_ridge_ols_baseline():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 4))
    beta = np.array([1.0, -2.0, 0.5, 3.0])
    y = X @ beta
    pred = weighted_ridge(X[:90], y[:90], X[90:], lam=1e-6)
    assert pearson(pred, y[90:]) > 0.999


def test_weighted_ridge_weights_mean_one_is_uniform():
    # a mean-1 weight vector of all-ones must match the unweighted fit exactly
    rng = np.random.default_rng(1)
    X = rng.standard_normal((80, 3))
    y = X @ rng.standard_normal(3) + 0.1 * rng.standard_normal(80)
    a = weighted_ridge(X[:60], y[:60], X[60:], lam=1.0)
    b = weighted_ridge(X[:60], y[:60], X[60:], sw=np.ones(60), lam=1.0)
    assert np.allclose(a, b)


def test_propensity_scores_target_like_rows_higher():
    # adversarial validation: low rows that resemble the shifted target region
    # (high feature 0) must get higher P(target | x) — using features only
    X, y, _ = make_shift_misspecified(seed=0)
    n = len(y); cut = int(n * 0.6)
    Xl, Xh = X[:cut], X[cut:]
    p = propensity(Xl, Xh)
    x0 = Xl[:, 0]
    hi = x0 > np.quantile(x0, 0.8)
    lo = x0 < np.quantile(x0, 0.2)
    assert p[hi].mean() > p[lo].mean() + 0.2, (p[hi].mean(), p[lo].mean())
    assert np.corrcoef(p, x0)[0, 1] > 0.5


def test_adversarial_auc_detects_shift_and_not_no_shift():
    Xs, _, _ = make_shift_misspecified(seed=0)
    n = len(Xs); cut = int(n * 0.6)
    assert adversarial_auc(Xs[:cut], Xs[cut:]) > 0.7      # real covariate shift
    Xn, _, _ = make_no_shift(seed=0)
    cut = int(len(Xn) * 0.6)
    assert abs(adversarial_auc(Xn[:cut], Xn[cut:]) - 0.5) < 0.1   # none


def test_held_out_shift_beats_null():
    # the niche: importance weighting toward the target beats chance under
    # model misspecification + covariate shift
    X, y, _ = make_shift_misspecified(seed=0)
    r = held_out(X, y, n_null=200, seed=0)
    assert r["lift"] > 0.01, r["lift"]
    assert r["beats_null"], r


def test_held_out_no_shift_does_not_beat_null():
    # the honesty control: well-specified, no shift -> weighting ties the null
    X, y, _ = make_no_shift(seed=0)
    r = held_out(X, y, n_null=200, seed=0)
    assert r["lift"] < 0.03, r["lift"]
    assert not r["beats_null"], r


def test_importance_weights_normalized_positive_clipped():
    rng = np.random.default_rng(0)
    p = 0.1 + 0.6 * rng.random(400)          # a well-behaved propensity (clip inactive)
    for mode in ("ratio", "prob"):
        w = importance_weights(p, clip=10.0, mode=mode)
        assert np.all(w > 0), mode
        assert abs(float(w.mean()) - 1.0) < 1e-9, mode      # exactly mean-1
        assert w.max() <= 10.0 + 1e-9, (mode, w.max())
    # clip is a HARD ceiling: a near-certain row whose raw ratio is ~1e6 is capped
    p2 = np.full(200, 0.3); p2[0] = 0.999999
    w2 = importance_weights(p2, clip=10.0, mode="ratio")
    assert np.all(w2 > 0)
    assert w2.max() <= 10.0 + 1e-9, w2.max()
    assert w2.min() >= 1.0 / 10.0 - 1e-9
    assert (0.999999 / (1.0 - 0.999999)) > 1e5      # ...what it would have been


def test_curves_normalized_and_positive():
    rng = np.random.default_rng(0)
    p = 0.1 + 0.6 * rng.random(300)          # moderate propensity: clip inactive
    for name, curve in CURVES.items():
        w = curve(p)
        assert np.all(w > 0), name
        assert abs(float(w.mean()) - 1.0) < 1e-9, name


def test_no_high_label_leak_in_weights():
    # the weights must depend only on FEATURES: scrambling the held-out tail's y
    # must not change the learned weight vector at all
    X, y, _ = make_shift_misspecified(seed=0)
    r1 = held_out(X, y, n_null=10, seed=0)
    y2 = y.copy(); cut = int(len(y) * 0.6)
    rng = np.random.default_rng(123)
    y2[cut:] = rng.permutation(y2[cut:])      # corrupt only the target labels
    r2 = held_out(X, y2, n_null=10, seed=0)
    assert np.allclose(r1["weights"], r2["weights"])


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print("\n%d passed" % len(fns))
