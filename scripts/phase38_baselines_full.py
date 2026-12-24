#!/usr/bin/env python3
"""Phase 38: does the model-family spread beat the screens people already use?

An earlier version of this comparison ran on ten benchmarks, which was too few
to separate anything: the bootstrap interval on the headline figure spanned
0.58 to 0.98. This runs the same comparison over the full 71-dataset suite,
where the interval is narrow enough for the ordering to mean something.

The competing screens are the ones a practitioner actually reaches for when a
benchmark looks too good, spanning three families:

  marginal        strongest single-feature Spearman correlation; strongest
                  single-feature mutual information; best single-feature AUC;
                  best single-feature decision stump.
  multivariate    absolute cross-validated accuracy of a linear model (the
                  "too good to be true" rule); linear minus random forest;
                  linear minus boosting.
  structural      concentration of random-forest importance mass (a leak
                  built from a few columns should concentrate importance).
  ours            family spread, and the anchor-calibrated ratio.

Privacy definitions -- differential privacy, k-anonymity, membership inference
-- are deliberately absent. They quantify whether individuals can be recovered
from a release, which is a different problem that shares the word "leakage".

The metric is threshold-free. Comparing screens by detection count would let
each cut-off be tuned on the benchmarks used to measure it, so instead every
dataset contributes one score under its circular label and one under its own
published label, and we report the AUC of separating those populations with a
bootstrap interval.

Run:  python scripts/phase38_baselines_full.py [--limit N]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard, _families, _pipe, tertiles        # noqa: E402

OUT = ROOT / "outputs" / "phase38"
SEED = 42
MAX_STUMP = 120          # cap the marginal scans on wide matrices
MAX_MI = 120


def circular_label(X, k=5, classes=3, seed=SEED):
    rng = np.random.default_rng(seed)
    cols = list(rng.choice(X.columns, size=min(k, X.shape[1]), replace=False))
    z = (X[cols] - X[cols].mean()) / X[cols].std().replace(0, 1)
    return tertiles(z.sum(axis=1).fillna(0.0),
                    labels=tuple(f"C{i}" for i in range(classes))), cols


def _codes(y):
    return pd.Categorical(y).codes.astype(float)


def _rank_cols(X, y, cap):
    """Pre-rank by correlation so capped scans favour the baselines."""
    cols = list(X.columns)
    if len(cols) <= cap:
        return cols
    yc = _codes(y); rs = []
    for c in cols:
        v = X[c].to_numpy(dtype=float)
        if np.nanstd(v) == 0:
            rs.append(0.0); continue
        r = spearmanr(v, yc, nan_policy="omit").statistic
        rs.append(abs(float(r)) if r is not None and np.isfinite(r) else 0.0)
    return [c for _, c in sorted(zip(rs, cols), key=lambda t: -t[0])][:cap]


def scores(X, y):
    """Every screen's score for one (X, y). Higher should mean more suspicious."""
    out, yc = {}, _codes(y)

    best = 0.0
    for c in X.columns:
        v = X[c].to_numpy(dtype=float)
        if np.nanstd(v) == 0:
            continue
        r = spearmanr(v, yc, nan_policy="omit").statistic
        if r is not None and np.isfinite(r):
            best = max(best, abs(float(r)))
    out["max_abs_corr"] = best

    sub = _rank_cols(X, y, MAX_MI)
    try:
        mi = mutual_info_classif(X[sub].fillna(0), y, random_state=SEED)
        out["max_mutual_info"] = float(np.max(mi)) if len(mi) else 0.0
    except Exception:                                              # noqa: BLE001
        out["max_mutual_info"] = float("nan")

    # one-vs-rest AUC of the single best feature
    yb = (yc > np.median(yc)).astype(int)
    bauc = 0.5
    for c in sub:
        v = np.nan_to_num(X[c].to_numpy(dtype=float))
        if np.std(v) == 0:
            continue
        try:
            a = roc_auc_score(yb, v)
            bauc = max(bauc, max(a, 1 - a))
        except Exception:                                          # noqa: BLE001
            pass
    out["best_single_auc"] = bauc

    lg = LeakGuard(X, y, seeds=(SEED,))
    stump_cols = _rank_cols(X, y, MAX_STUMP)
    bs = 0.0
    for c in stump_cols[:40]:
        m = _pipe(DecisionTreeClassifier(max_depth=1, random_state=SEED))
        bs = max(bs, float(np.mean(lg._cv_accuracy(m, X=X[[c]]))))
    out["best_stump"] = bs

    fam = _families(SEED)
    acc = {k: float(np.mean(lg._cv_accuracy(fam[k]))) for k in fam}
    out["linear_accuracy"] = acc["linear"]
    out["linear_minus_forest"] = acc["linear"] - acc["forest"]
    out["linear_minus_boosting"] = acc["linear"] - acc["boosting"]
    out["family_spread"] = acc["linear"] - max(acc["forest"], acc["boosting"])

    try:
        rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
        rf.fit(X.fillna(X.median()), y)
        imp = np.sort(rf.feature_importances_)[::-1]
        out["importance_concentration"] = float(imp[:5].sum() / max(imp.sum(), 1e-9))
    except Exception:                                              # noqa: BLE001
        out["importance_concentration"] = float("nan")
    return out


def auc(pos, neg):
    pos = [v for v in pos if np.isfinite(v)]
    neg = [v for v in neg if np.isfinite(v)]
    if not pos or not neg:
        return float("nan"), (float("nan"),) * 2
    obs = np.mean([[1.0 if a > b else 0.5 if a == b else 0.0 for b in neg] for a in pos])
    rng = np.random.default_rng(0); bs = []
    P, N = np.array(pos), np.array(neg)
    for _ in range(3000):
        i = rng.integers(0, len(P), len(P)); j = rng.integers(0, len(N), len(N))
        bs.append(np.mean([[1.0 if a > b else 0.5 if a == b else 0.0
                            for b in N[j]] for a in P[i]]))
    return float(obs), tuple(np.percentile(bs, [2.5, 97.5]))


def load_suites(limit):
    """The same 71 benchmarks used in phases 30 and 36."""
    from phase19_leakguard_external import datasets as base_sets
    from phase30_wide_audit import OPENML, load_openml
    from phase36_wide_audit_v2 import CANDIDATES, load as load36, ALREADY
    out = []
    for name, (X, y, _note) in base_sets().items():
        out.append((name, X.reset_index(drop=True), pd.Series(y).reset_index(drop=True)))
    for name, did in OPENML:
        try:
            X, y = load_openml(name, did)
            out.append((name, X, y))
        except Exception:                                          # noqa: BLE001
            pass
    for name, did in CANDIDATES:
        if name in ALREADY:
            continue
        try:
            X, y = load36(did)
            out.append((name, X, y))
        except Exception:                                          # noqa: BLE001
            pass
    return out[:limit] if limit else out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "baselines_full.json"

    print("loading suites...", flush=True)
    suites = load_suites(args.limit)
    print(f"  {len(suites)} benchmarks\n", flush=True)

    rows = []
    for name, X, y_h in suites:
        t0 = time.time()
        y_c, planted = circular_label(X)
        if y_c is None:
            print(f"  {name}: anchor not constructible; skipped", flush=True)
            continue
        try:
            sc = scores(X, y_c.reset_index(drop=True))
            sh = scores(X, y_h.reset_index(drop=True))
        except Exception as exc:                                   # noqa: BLE001
            print(f"  {name}: FAILED {type(exc).__name__}", flush=True)
            continue
        rows.append({"dataset": name, "n": int(len(X)), "p": int(X.shape[1]),
                     "circular": {k: (None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 5)) for k, v in sc.items()},
                     "honest": {k: (None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 5)) for k, v in sh.items()},
                     "seconds": round(time.time() - t0, 1)})
        print(f"  [{len(rows):>2}] {name:<22} spread {sc['family_spread']:+.3f}/"
              f"{sh['family_spread']:+.3f}   corr {sc['max_abs_corr']:.3f}/"
              f"{sh['max_abs_corr']:.3f}   ({time.time()-t0:.0f}s)", flush=True)
        dest.write_text(json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(),
                                    "n_benchmarks": len(rows), "rows": rows}, indent=2))

    methods = list(rows[0]["circular"].keys()) if rows else []
    summary = {}
    print("\n" + "=" * 76)
    print(f"{'method':<28}{'sep AUC':>9}{'95% CI':>20}{'n':>5}")
    for m in methods:
        pos = [r["circular"][m] for r in rows if r["circular"][m] is not None]
        neg = [r["honest"][m] for r in rows if r["honest"][m] is not None]
        a, (lo, hi) = auc(pos, neg)
        summary[m] = {"separation_auc": round(a, 4),
                      "ci95": [round(lo, 4), round(hi, 4)], "n": len(pos)}
        print(f"  {m:<26}{a:>9.3f}   [{lo:.3f}, {hi:.3f}]{len(pos):>5}")

    dest.write_text(json.dumps({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Threshold-free comparison over the full suite. Privacy "
                "definitions are deliberately excluded: they address individual "
                "re-identification, not target leakage.",
        "n_benchmarks": len(rows), "summary": summary, "rows": rows}, indent=2))
    print(f"\nwrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
