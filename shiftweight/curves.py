"""Propensity -> sample-weight curves (the selection menu).

Every curve is **upweight-high-propensity**: the more a training row looks like
the TARGET, the *more* weight it gets — because the whole point is to tilt the
fit toward the region it will be scored on. Curves are renormalized to be strictly
positive with mean 1, so a weighting only moves attention around — it never
secretly changes the effective sample size or regularization versus a uniform fit.

``ratio`` and ``prob`` are the principled density-ratio / probability tilts (they
reuse :func:`propensity.importance_weights`); ``rank_high`` and ``sigmoid`` are
rank-based and so robust to a miscalibrated classifier — selection in
``validate.held_out`` tries all four and keeps whichever transfers best.
"""

from __future__ import annotations

import numpy as np

from .propensity import importance_weights

_FLOOR = 0.05


def rank01(v) -> np.ndarray:
    """Rank-normalize to ``[0, 1]`` (smallest -> 0, largest -> 1)."""
    v = np.asarray(v, float).ravel()
    n = len(v)
    if n <= 1:
        return np.zeros(n)
    return v.argsort().argsort() / (n - 1)


def normalize(w) -> np.ndarray:
    """Strictly positive, mean-1 weights."""
    w = np.asarray(w, float).ravel()
    w = np.clip(w, _FLOOR, None)
    m = w.mean()
    return w / m if m > 0 else np.ones_like(w)


def ratio(p) -> np.ndarray:
    """Density-ratio importance weight ``p / (1 - p)`` (clipped, mean-1)."""
    return importance_weights(p, mode="ratio")


def prob(p) -> np.ndarray:
    """Weight proportional to the target-probability ``p`` itself (mean-1)."""
    return importance_weights(p, mode="prob")


def rank_high(p, floor=_FLOOR) -> np.ndarray:
    """Weight rises linearly with the propensity *rank*: most target-like -> most
    weight. Scale-free, so a poorly-calibrated classifier still ranks usefully."""
    r = rank01(p)
    return normalize(floor + (1.0 - floor) * r)


def sigmoid(p, gain=8.0, mid=0.5) -> np.ndarray:
    """Smooth upweight-high gate on the propensity rank, centered at the median —
    a soft top-k that concentrates weight on the most target-like rows."""
    r = rank01(p)
    w = 1.0 / (1.0 + np.exp(-gain * (r - mid)))
    return normalize(w)


CURVES = {"ratio": ratio, "prob": prob, "rank_high": rank_high, "sigmoid": sigmoid}
