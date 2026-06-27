"""Adversarial validation: a numpy logistic regression that learns to tell the
TARGET (held-out / test) rows from the TRAINING rows using **features only** —
never ``y`` — plus the propensity → importance-weight maps built on top of it.

The propensity ``P(target | x)`` is exactly Kaggle "adversarial validation": if a
classifier can separate train from target, the distributions differ (covariate
shift), and a training row's propensity is how much it *looks like* the target.
Upweighting high-propensity rows tilts the fit toward the region it will be scored
on. That helps when the model is **misspecified** under shift and ties the null
when it isn't — which is why nothing here is trusted until ``validate.held_out``
checks it against a held-out null.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-6


def _standardize(X, mu, sd):
    return (np.asarray(X, float) - mu) / sd


def logistic(Xtr_pos, Xtr_neg, iters=300, lr=0.1, l2=1.0):
    """Binary logistic regression by gradient descent: ``pos`` rows are class 1,
    ``neg`` rows class 0. Inputs are assumed already standardized. ``l2`` is an
    L2 penalty on the weights (not the bias). Returns ``(w, b)``."""
    Xp = np.asarray(Xtr_pos, float)
    Xn = np.asarray(Xtr_neg, float)
    X = np.vstack([Xp, Xn])
    y = np.concatenate([np.ones(len(Xp)), np.zeros(len(Xn))])
    n, p = X.shape
    w = np.zeros(p)
    b = 0.0
    for _ in range(iters):
        z = np.clip(X @ w + b, -30.0, 30.0)
        pr = 1.0 / (1.0 + np.exp(-z))
        g = pr - y
        gw = (X.T @ g + l2 * w) / n
        gb = float(g.mean())
        w -= lr * gw
        b -= lr * gb
    return w, b


def propensity(X_train, X_target, iters=300, lr=0.1, l2=1.0):
    """``P(target | x)`` for every TRAINING row.

    Standardize using the *combined* train+target statistics (so a feature that
    only shifts in scale still lines up), fit ``target(1)`` vs ``train(0)``, and
    score the training rows. Uses ``X_target`` features only — never its ``y``."""
    Xtr = np.asarray(X_train, float)
    Xta = np.asarray(X_target, float)
    both = np.vstack([Xtr, Xta])
    mu = both.mean(axis=0)
    sd = both.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Ztr = _standardize(Xtr, mu, sd)
    Zta = _standardize(Xta, mu, sd)
    w, b = logistic(Zta, Ztr, iters=iters, lr=lr, l2=l2)
    z = np.clip(Ztr @ w + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _auc(scores, labels) -> float:
    """Mann-Whitney AUC of ``scores`` separating ``labels`` (1 vs 0)."""
    scores = np.asarray(scores, float).ravel()
    labels = np.asarray(labels).ravel()
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def adversarial_auc(X_train, X_target, seed=0, iters=300, lr=0.1, l2=1.0) -> float:
    """How separable are train and target? Fit the propensity classifier on one
    half of each and score the held-out halves; the pooled AUC is the standard
    adversarial-validation shift diagnostic (``~0.5`` = no shift, ``->1`` = strong
    shift). Features only — labels never enter."""
    Xtr = np.asarray(X_train, float)
    Xta = np.asarray(X_target, float)
    both = np.vstack([Xtr, Xta])
    mu = both.mean(axis=0)
    sd = np.where(both.std(axis=0) > 0, both.std(axis=0), 1.0)
    rng = np.random.default_rng(seed)
    mtr = rng.permutation(len(Xtr)) < len(Xtr) // 2
    mta = rng.permutation(len(Xta)) < len(Xta) // 2
    w, b = logistic(_standardize(Xta[mta], mu, sd), _standardize(Xtr[mtr], mu, sd),
                    iters=iters, lr=lr, l2=l2)
    Zev = _standardize(np.vstack([Xta[~mta], Xtr[~mtr]]), mu, sd)
    lab = np.concatenate([np.ones((~mta).sum()), np.zeros((~mtr).sum())])
    return _auc(Zev @ w + b, lab)


def importance_weights(p, clip=10.0, mode="ratio"):
    """Map propensity ``p = P(target | x)`` to mean-1, strictly-positive weights.

    * ``mode="ratio"`` — the density-ratio estimate ``p / (1 - p)``; this is the
      principled importance weight (target density over train density).
    * ``mode="prob"`` — just ``p``; a gentler tilt toward target-like rows.

    The result is normalized to mean 1 and then hard-clamped to ``[1/clip, clip]``
    so a single near-certain row can't dominate (the standard fix for the high
    variance that makes naive importance weighting overfit). For a well-behaved
    propensity the clamp is inactive and the weights are exactly mean-1; ``clip`` is
    a hard ceiling on how many times the average weight any one row may carry."""
    p = np.clip(np.asarray(p, float).ravel(), _EPS, 1.0 - _EPS)
    if mode == "ratio":
        w = p / (1.0 - p)
    elif mode == "prob":
        w = p.copy()
    else:
        raise ValueError("mode must be 'ratio' or 'prob'")
    w = w / w.mean()                          # mean-1...
    return np.clip(w, 1.0 / clip, clip)       # ...then hard-clamp extremes
