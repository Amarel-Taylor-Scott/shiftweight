"""Held-out + null validation for propensity / adversarial-validation weighting.

The honest question is: does tilting the fit toward target-like rows actually help
on rows the model never trained on? We answer it without ever peeking at the
target's labels:

1. split the rows by order into ``low`` (first ``low_frac``, the *training* set we
   have labels for) and ``high`` (the *target* we'll be scored on);
2. fit adversarial-validation propensity of ``low`` rows against ``high`` **features
   only** (``high`` ``y`` is never touched), and from it build a candidate weight
   vector for every (mode, curve) pair;
3. **select** the best pair by a ``low``-only 2-fold *importance-weighted* transfer
   — train on half of ``low`` with the candidate weights, score the other half with
   a propensity-weighted correlation (so the score rewards doing well on the
   target-like sub-population, which is the only label-free signal of shift). The
   ``high`` rows are never used here, so selection doesn't peek;
4. refit on all of ``low`` with the chosen weights and score the untouched ``high``
   rows with a *plain* (unweighted, true-label) Pearson — that is the reported
   ``learned`` transfer;
5. compare against (a) uniform weighting and (b) a **magnitude-matched null**: the
   chosen weight vector *permuted* across the ``low`` rows (same weights, structure
   destroyed), refit, and scored on ``high``, ``n_null`` times.

``beats_null`` is ``True`` only when ``learned`` beats both the uniform baseline and
the null's 95th percentile. If it doesn't, the honest verdict is 'no gain' — which
is exactly what you should see when the model is well-specified and there is no
shift worth correcting.
"""

from __future__ import annotations

import numpy as np

from .core import pearson, weighted_ridge
from .curves import CURVES
from .propensity import propensity


def _wpearson(a, b, w) -> float:
    """Importance-weighted Pearson — correlation that counts each row by ``w``."""
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    w = np.asarray(w, float).ravel()
    s = w.sum()
    if s <= 0:
        return pearson(a, b)
    w = w / s
    a = a - (w * a).sum()
    b = b - (w * b).sum()
    cov = float((w * a * b).sum())
    va = float((w * a * a).sum())
    vb = float((w * b * b).sum())
    d = np.sqrt(va * vb)
    return cov / d if d > 0 else 0.0


def held_out(X, y, *, low_frac=0.6, n_null=200, lam=1.0, seed=0,
             iters=300, lr=0.1, l2=1.0, clip=10.0) -> dict:
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    n = len(y)
    cut = max(2, int(n * low_frac))
    low, high = np.arange(cut), np.arange(cut, n)
    Xl, yl, Xh, yh = X[low], y[low], X[high], y[high]

    # propensity of each LOW row to look like the TARGET (high features only)
    p = propensity(Xl, Xh, iters=iters, lr=lr, l2=l2)

    # --- selection: low-only 2-fold importance-weighted transfer, averaged over a
    # few fixed splits (same splits for every candidate -> a fair comparison; the
    # high rows are never seen here, so selection doesn't peek). The eval fold is
    # scored with a propensity-weighted correlation so the winner is the curve that
    # does best on the target-like sub-population — the label-free signal of shift.
    srng = np.random.default_rng(seed + 1)
    splits = []
    for _ in range(3):
        perm = srng.permutation(cut)
        splits.append((perm[:cut // 2], perm[cut // 2:]))

    def transfer(w):
        tot = 0.0
        for fa, fb in splits:
            tot += _wpearson(weighted_ridge(Xl[fa], yl[fa], Xl[fb], sw=w[fa], lam=lam), yl[fb], w[fb])
            tot += _wpearson(weighted_ridge(Xl[fb], yl[fb], Xl[fa], sw=w[fb], lam=lam), yl[fa], w[fa])
        return tot / (2 * len(splits))

    best = None
    for cname, curve in CURVES.items():
        w = curve(p)
        score = transfer(w)
        if best is None or score > best[0]:
            best = (score, cname, w)
    _, best_mode, w = best

    # --- honest held-out report (high labels never used to choose anything) ---
    learned = pearson(weighted_ridge(Xl, yl, Xh, sw=w, lam=lam), yh)
    uniform = pearson(weighted_ridge(Xl, yl, Xh, lam=lam), yh)

    # --- magnitude-matched null: permute the chosen weights across low rows ---
    rng = np.random.default_rng(seed)
    nulls = np.empty(n_null)
    for i in range(n_null):
        wn = w[rng.permutation(len(w))]
        nulls[i] = pearson(weighted_ridge(Xl, yl, Xh, sw=wn, lam=lam), yh)
    p95 = float(np.quantile(nulls, 0.95))

    return {
        "learned": learned, "uniform": uniform, "lift": learned - uniform,
        "null_p95": p95, "null_mean": float(nulls.mean()),
        "null_p": float((nulls >= learned).mean()),
        "beats_null": bool(learned > p95 and (learned - uniform) > 0.005),
        "best_mode": best_mode, "propensity": p, "weights": w,
    }
