"""Numeric core: ``pearson`` plus a sample-weighted ridge solved via the Gram
trick, so every refit (and every null permutation) stays cheap.

Sample weights are the usual WLS weights, normalized to mean 1 so they don't
change the effective amount of regularization — only *where* the fit pays
attention. The Gram solve (an ``8x8`` system for ``p=8`` features) makes the
200-permutation null essentially free.
"""

from __future__ import annotations

import numpy as np


def pearson(a, b) -> float:
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b / d) if d > 0 else 0.0


def weighted_ridge(Xtr, ytr, Xev, sw=None, lam=1.0):
    """Sample-weighted ridge via the Gram solve; predict ``Xev``.

    ``sw`` is normalized to mean 1 (a uniform fit is exactly ``sw=None``)."""
    Xtr = np.asarray(Xtr, float)
    ytr = np.asarray(ytr, float).ravel()
    Xev = np.asarray(Xev, float)
    n, p = Xtr.shape
    w = np.ones(n) if sw is None else np.asarray(sw, float).ravel()
    w = w / w.mean() if w.mean() > 0 else np.ones(n)
    sw_sum = w.sum()
    mu = (Xtr * w[:, None]).sum(axis=0) / sw_sum         # weighted column means
    ybar = float((ytr * w).sum() / sw_sum)
    Xc = Xtr - mu
    A = Xc.T @ (Xc * w[:, None])
    b = Xc.T @ (w * (ytr - ybar))
    beta = np.linalg.solve(A + lam * np.eye(p), b)
    return (Xev - mu) @ beta + ybar
