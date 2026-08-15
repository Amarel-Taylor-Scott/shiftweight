"""UNG node adapters for shiftweight — adversarial-validation covariate-shift weights.

Pure top-level functions over the documented public API (``propensity``,
``importance_weights``, ``adversarial_auc``, ``held_out``).  Matrices and
vectors cross the boundary as nested lists; numpy arrays never leak out.
Stochastic steps are seeded, so every node is deterministic given ``seed``.
Each function returns a dict keyed by its declared output port names.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from shiftweight import adversarial_auc, held_out, importance_weights, propensity


def _jsonable(obj: Any) -> Any:
    """Convert numpy scalars/arrays (and containers of them) to plain JSON types."""
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    return obj


def compute_weights(X_train: list[list[float]], X_target: list[list[float]],
                    mode: str = "ratio", clip: float = 10.0, iters: int = 300,
                    lr: float = 0.1, l2: float = 1.0) -> dict[str, Any]:
    """Mean-1 importance weights for training rows by how target-like they look (features only)."""
    p = propensity(np.asarray(X_train, float), np.asarray(X_target, float),
                   iters=int(iters), lr=float(lr), l2=float(l2))
    w = importance_weights(p, clip=float(clip), mode=mode)
    return {"weights": _jsonable(w), "report": {"propensity": _jsonable(p)}}


def compute_adversarial_auc(X_train: list[list[float]], X_target: list[list[float]],
                            seed: int = 0, iters: int = 300, lr: float = 0.1,
                            l2: float = 1.0) -> dict[str, Any]:
    """Adversarial-validation AUC between train and target rows (~0.5 = no shift, ->1 = strong shift)."""
    auc = adversarial_auc(np.asarray(X_train, float), np.asarray(X_target, float),
                          seed=int(seed), iters=int(iters), lr=float(lr),
                          l2=float(l2))
    return {"report": {"auc": float(auc)}}


def validate_held_out(X: list[list[float]], y: list[float], low_frac: float = 0.6,
                      n_null: int = 200, lam: float = 1.0, seed: int = 0,
                      iters: int = 300, lr: float = 0.1, l2: float = 1.0,
                      clip: float = 10.0) -> dict[str, Any]:
    """Select a shift-correction curve on the early rows and validate on held-out rows vs a permutation null."""
    rep = held_out(np.asarray(X, float), np.asarray(y, float),
                   low_frac=float(low_frac), n_null=int(n_null), lam=float(lam),
                   seed=int(seed), iters=int(iters), lr=float(lr), l2=float(l2),
                   clip=float(clip))
    return {"report": _jsonable(rep)}


_TAGS = ["license.mit", "runtime.python"]
_XTR = {"name": "X_train", "type_id": "amarel.types.matrix",
        "description": "Training-row features (nested lists); labels never used."}
_XTA = {"name": "X_target", "type_id": "amarel.types.matrix",
        "description": "Target/test-row features (nested lists); labels never used."}

NODES = [
    {
        "fn": compute_weights,
        "id": "amarel.shiftweight.compute-weights",
        "capabilities": ["weights.compute", "weights.covariate-shift"],
        "summary": "Adversarial-validation importance weights: upweight training rows that look like the target.",
        "inputs": [_XTR, _XTA],
        "outputs": [
            {"name": "weights", "type_id": "amarel.types.weights",
             "description": "Per-training-row weights, mean 1, clamped to [1/clip, clip]."},
            {"name": "report", "type_id": "amarel.types.report",
             "description": "{'propensity': [P(target|x) per training row]}."},
        ],
        "parameters": [
            {"name": "mode", "value_type": "string", "default": "ratio",
             "required": False, "choices": ["ratio", "prob"]},
            {"name": "clip", "value_type": "number", "default": 10.0, "required": False},
            {"name": "iters", "value_type": "integer", "default": 300, "required": False},
            {"name": "lr", "value_type": "number", "default": 0.1, "required": False},
            {"name": "l2", "value_type": "number", "default": 1.0, "required": False},
        ],
        "effects": [],
        "determinism": "deterministic",
        "idempotency": "idempotent",
        "tags": _TAGS,
    },
    {
        "fn": compute_adversarial_auc,
        "id": "amarel.shiftweight.adversarial-auc",
        "capabilities": ["shift.diagnose"],
        "summary": "Quantify train-vs-target covariate shift with the standard adversarial-validation AUC.",
        "inputs": [_XTR, _XTA],
        "outputs": [
            {"name": "report", "type_id": "amarel.types.report",
             "description": "{'auc': float} — ~0.5 means no shift, toward 1 means strong shift."},
        ],
        "parameters": [
            {"name": "seed", "value_type": "integer", "default": 0, "required": False},
            {"name": "iters", "value_type": "integer", "default": 300, "required": False},
            {"name": "lr", "value_type": "number", "default": 0.1, "required": False},
            {"name": "l2", "value_type": "number", "default": 1.0, "required": False},
        ],
        "effects": [],
        "determinism": "deterministic",
        "idempotency": "idempotent",
        "tags": _TAGS,
    },
    {
        "fn": validate_held_out,
        "id": "amarel.shiftweight.validate-held-out",
        "capabilities": ["weights.validate", "validation.null-controlled"],
        "summary": "Held-out validation of shift-correction weights against uniform and a magnitude-matched permutation null.",
        "inputs": [
            {"name": "X", "type_id": "amarel.types.matrix",
             "description": "Feature matrix, rows in time order (nested lists)."},
            {"name": "y", "type_id": "amarel.types.vector",
             "description": "Target vector aligned with the rows of X."},
        ],
        "outputs": [
            {"name": "report", "type_id": "amarel.types.report",
             "description": "{learned, uniform, lift, null_p95, null_mean, null_p, beats_null, best_mode, propensity, weights}."},
        ],
        "parameters": [
            {"name": "low_frac", "value_type": "number", "default": 0.6, "required": False},
            {"name": "n_null", "value_type": "integer", "default": 200, "required": False},
            {"name": "lam", "value_type": "number", "default": 1.0, "required": False},
            {"name": "seed", "value_type": "integer", "default": 0, "required": False},
            {"name": "iters", "value_type": "integer", "default": 300, "required": False},
            {"name": "lr", "value_type": "number", "default": 0.1, "required": False},
            {"name": "l2", "value_type": "number", "default": 1.0, "required": False},
            {"name": "clip", "value_type": "number", "default": 10.0, "required": False},
        ],
        "effects": [],
        "determinism": "deterministic",
        "idempotency": "idempotent",
        "tags": _TAGS,
    },
]
