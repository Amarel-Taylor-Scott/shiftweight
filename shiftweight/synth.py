"""Synthetic datasets that isolate when propensity weighting genuinely helps —
and when honesty demands it must NOT.

* ``make_shift_misspecified`` — **model misspecification + covariate shift**, the
  case importance weighting is for. Feature 0 *modulates the effect of feature 1*:
  ``y = x1 * (1 + 1.5 * x0) + 0.3 * (other feats) + noise``. A single linear
  coefficient on ``x1`` can't capture that interaction, so the best linear slope it
  can use depends on the local value of ``x0``. The TARGET (the held-out tail) is
  shifted to high ``x0`` (``x0 += 2.5``), where the true ``x1`` slope is much
  steeper. Adversarial-validation propensity flags the few TRAIN rows that already
  have high ``x0`` (they look like the target); upweighting them pulls the fitted
  ``x1`` slope toward the target region -> better held-out. The win is real and
  beats the null.
* ``make_no_shift`` — a well-specified linear truth (``y = X @ beta``) with the
  target drawn from the SAME distribution as the training rows. Propensity is ~0.5
  everywhere, importance weights are ~uniform, and since the model is already
  correct no reweighting can help. The honest verdict here is 'no gain over null'.
"""

from __future__ import annotations

import numpy as np


def make_shift_misspecified(n=2000, p=8, seed=0, shift=3.0, inter=1.5,
                            noise=0.4, base=0.2, tail=0.95, high_frac=0.4):
    """Interaction (misspecification) + a covariate shift in feature 0, so tilting
    the linear fit toward target-like rows genuinely pays off.

    Feature 0 modulates the slope of feature 1 (``y = x1*(1 + inter*x0) + ...``) —
    an interaction a single linear coefficient can't capture. A target-like
    subpopulation (``x0 += shift``) makes up only a ``base`` fraction of the
    training rows but the bulk (``tail``) of the held-out tail, so the fit is
    learned mostly on the *shallow* subpopulation yet scored mostly on the *steep*
    one. Upweighting the training rows that look like the target (high feature 0,
    which adversarial-validation propensity selects) recovers the steep slope.
    The subpopulation is a real chunk of the training rows — not a thin tail — so
    the reweighted fit stays low-variance and the win is real.

    Returns ``(X, y, {})``."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    beta_rest = rng.standard_normal(p - 2)
    hi = int(n * (1.0 - high_frac))
    grp = rng.random(n) < base                 # target-like subpop in the train rows
    grp[hi:] = rng.random(n - hi) < tail       # ...and the bulk of the held-out tail
    X[grp, 0] += shift                         # the subpop lives at high feature 0
    # feature 0 modulates the effect of feature 1 — a linear coef can't capture it
    y = (X[:, 1] * (1.0 + inter * X[:, 0])
         + 0.3 * (X[:, 2:] @ beta_rest)
         + noise * rng.standard_normal(n))
    return X, y, {}


def make_no_shift(n=2000, p=8, seed=0, noise=0.5):
    """Well-specified linear truth, target drawn from the SAME distribution as the
    training rows — no shift, nothing for importance weighting to fix.

    Returns ``(X, y, {})``."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    beta = rng.standard_normal(p)
    y = X @ beta + noise * rng.standard_normal(n)
    return X, y, {}
