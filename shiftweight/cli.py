"""``shiftweight`` CLI — a transparent demo and fit-your-own-CSV.

    shiftweight demo                              # misspecified+shift vs a no-shift control
    shiftweight fit train.csv --target y          # weight by held-out-tail propensity + null verdict
    shiftweight fit train.csv --target y --test test.csv   # weight toward a real test set
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from .synth import make_shift_misspecified, make_no_shift
from .propensity import propensity, importance_weights, adversarial_auc
from .validate import held_out


def _verdict(beats):
    return ("REAL — beats held-out null" if beats
            else "no gain over null (the honest answer)")


def _show(r):
    print("  best weight curve : %s" % r["best_mode"])
    print("  held-out transfer : %.4f   (uniform %.4f, lift %+.4f)"
          % (r["learned"], r["uniform"], r["lift"]))
    print("  null p95 / p      : %.4f / %.3f" % (r["null_p95"], r["null_p"]))
    print("  VERDICT           : %s" % _verdict(r["beats_null"]))


def cmd_demo(_a) -> int:
    print("Sample weights come from ADVERSARIAL VALIDATION: a classifier learns to")
    print("tell TRAIN rows from the TARGET (held-out) rows using FEATURES ONLY, and")
    print("each train row is weighted by how much it looks like the target — so the")
    print("fit concentrates where it will be scored. Every result is checked on a")
    print("held-out split against a magnitude-matched null.\n")

    print("## 1. Misspecification + covariate shift (a target-like subpopulation the")
    print("##    linear fit under-weights — importance weighting should genuinely help)")
    X, y, _ = make_shift_misspecified(seed=0)
    r = held_out(X, y, seed=0)
    _show(r)
    n = len(y); cut = int(n * 0.6)
    x0 = X[:cut, 0]; w = r["weights"]
    tl = x0 > np.quantile(x0, 0.8)
    print("  -> mean weight on the most target-like train rows %.2f vs the rest %.2f\n"
          % (float(w[tl].mean()), float(w[~tl].mean())))

    print("## 2. No-shift control (well-specified linear truth, same distribution —")
    print("##    importance weighting must NOT beat the null)")
    X, y, _ = make_no_shift(seed=8)
    _show(held_out(X, y, seed=0))
    return 0


def _read_csv(path):
    with open(path, newline="") as f:
        rdr = csv.reader(f)
        header = next(rdr)
        rows = [row for row in rdr if row]
    return header, rows


def _load_train(path, target):
    header, rows = _read_csv(path)
    if target not in header:
        raise SystemExit("shiftweight: target %r not found in %s" % (target, path))
    ti = header.index(target)
    fi = [i for i in range(len(header)) if i != ti]
    X = np.array([[float(row[i]) for i in fi] for row in rows], float)
    y = np.array([float(row[ti]) for row in rows], float)
    return X, y, [header[i] for i in fi]


def _load_features(path, feat_names):
    header, rows = _read_csv(path)
    idx = []
    for nm in feat_names:
        if nm not in header:
            raise SystemExit("shiftweight: test file %s is missing feature %r" % (path, nm))
        idx.append(header.index(nm))
    return np.array([[float(row[i]) for i in idx] for row in rows], float)


def cmd_fit(a) -> int:
    X, y, names = _load_train(a.file, a.target)
    print("# %s: %d rows x %d feats" % (a.file, *X.shape))

    if a.test:
        Xt = _load_features(a.test, names)
        print("# %s: %d target rows (features only)\n" % (a.test, len(Xt)))
        auc = adversarial_auc(X, Xt)
        p = propensity(X, Xt)
        w = importance_weights(p, clip=a.clip, mode=a.mode)
        print("  adversarial AUC   : %.3f   (~0.5 = no shift, ->1 = strong shift)" % auc)
        print("  weights (%s)    : min %.2f  median %.2f  max %.2f"
              % (a.mode, float(w.min()), float(np.median(w)), float(w.max())))
        order = np.argsort(-p)
        print("  most test-like train rows:",
              ", ".join(str(int(i)) for i in order[:8]))
        # honesty check: does propensity weighting beat a null on YOUR data + model?
        # (uses the train tail as a proxy target, since the real test has no labels)
        print("\n  internal held-out check (train tail as proxy target):")
        _show(held_out(X, y, lam=a.lam, n_null=a.n_null, clip=a.clip, seed=0))
        warranted = "yes" if auc > 0.6 else "no — train and test look alike"
        print("\n  shift present (AUC>0.6)? %s" % warranted)
        return 0

    r = held_out(X, y, lam=a.lam, n_null=a.n_null, clip=a.clip, seed=0)
    print()
    _show(r)
    order = np.argsort(-r["weights"])
    print("\n  most up-weighted (target-like) rows:",
          ", ".join(str(int(i)) for i in order[:8]))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="shiftweight", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="misspecified+shift niche + a no-shift control"
                   ).set_defaults(fn=cmd_demo)
    p = sub.add_parser("fit", help="learn propensity sample weights on your CSV")
    p.add_argument("file")
    p.add_argument("--target", required=True)
    p.add_argument("--test", help="optional test/target CSV (features only used)")
    p.add_argument("--mode", default="ratio", choices=["ratio", "prob"],
                   help="importance-weight map for --test (default: ratio)")
    p.add_argument("--clip", type=float, default=10.0, help="weight clip")
    p.add_argument("--n-null", type=int, default=200, dest="n_null")
    p.add_argument("--lam", type=float, default=1.0, help="ridge strength")
    p.set_defaults(fn=cmd_fit)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
