"""shiftweight — covariate-shift correction by ADVERSARIAL VALIDATION.

Train a classifier to tell your TRAINING rows from the TARGET (test / held-out)
rows using FEATURES ONLY — never ``y`` — then weight each training row by how much
it looks like the target, so the fit concentrates on the region it will actually be
scored on. The weighting is validated on a held-out split against a magnitude-
matched null, so a reported gain is real, not memorized. numpy-only.

Honesty: importance-weighting toward the target helps under model
**misspecification + shift**, but ties the null when the model is well-specified —
and naive versions overfit. The held-out + null verdict tells you which case you're
in.

    from shiftweight import held_out
    from shiftweight.synth import make_shift_misspecified
    X, y, _ = make_shift_misspecified()
    r = held_out(X, y)
    print(r["uniform"], r["learned"], r["beats_null"])
"""

from __future__ import annotations

from . import synth
from .core import pearson, weighted_ridge
from .propensity import logistic, propensity, importance_weights, adversarial_auc
from .curves import CURVES, ratio, prob, rank_high, sigmoid, normalize, rank01
from .validate import held_out

__all__ = [
    "synth", "pearson", "weighted_ridge",
    "logistic", "propensity", "importance_weights", "adversarial_auc",
    "CURVES", "ratio", "prob", "rank_high", "sigmoid", "normalize", "rank01",
    "held_out",
]
__version__ = "0.1.0"
