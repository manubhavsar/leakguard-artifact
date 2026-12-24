#!/usr/bin/env python3
"""Phase 32: is the family-spread detector better than the obvious heuristics?

A new detector has to beat what a careful practitioner would already try. The
comparison here is deliberately not against differential privacy, k-anonymity
or membership inference: those quantify whether individuals can be recovered
from a released dataset, which is a different problem that shares a word. The
relevant baselines for *target* leakage are the screens people actually reach
for when a benchmark looks too good.

  max_abs_corr      The strongest single-feature association with the label.
                    A composite label should show high marginal correlation
                    with its constituents.

  linear_accuracy   The "too good to be true" heuristic: a linear model's
                    cross-validated accuracy, judged in absolute terms.

  best_stump        The best single-feature decision stump. Catches the case
                    where one column nearly determines the target.

  family_spread     Ours: linear accuracy minus the best flexible family.

Thresholds are the problem with comparing screens, because any of these can
be made to look good by tuning its cut-off on the benchmarks used to test it.
So the headline metric is threshold-free: each benchmark contributes one score
under its circular label and one under its honest label, and we report the AUC
of separating the two populations. AUC 1.0 means some threshold separates them
perfectly; 0.5 means the score carries no information about leakage.

Run:  python scripts/phase32_detector_baselines.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard, _families, _pipe                  # noqa: E402
from phase19_leakguard_external import circular_label, datasets    # noqa: E402

OUT = ROOT / "outputs" / "phase32"
SEED = 42


def _codes(y: pd.Series) -> np.ndarray:
    return pd.Categorical(y).codes.astype(float)


def max_abs_corr(lg: LeakGuard) -> float:
    yc = _codes(lg.y)
    best = 0.0
    for c in lg.X.columns:
        v = lg.X[c].to_numpy(dtype=float)
        if np.nanstd(v) == 0:
            continue
        r = spearmanr(v, yc, nan_policy="omit").statistic
        if r is not None and np.isfinite(r):
            best = max(best, abs(float(r)))
    return best


def linear_accuracy(lg: LeakGuard) -> float:
    return float(np.mean(lg._cv_accuracy(_families(SEED)["linear"])))


MAX_STUMP_COLS = 200


def best_stump(lg: LeakGuard) -> float:
    """Best single-feature stump. On wide matrices the candidates are the 200
    most label-correlated columns rather than all of them: scanning every
    column of a 4,096-dimensional set costs more than the whole rest of the
    comparison, and pre-ranking by correlation can only help this baseline,
    which keeps the comparison honest in its favour."""
    cols = list(lg.X.columns)
    if len(cols) > MAX_STUMP_COLS:
        yc = _codes(lg.y)
        rs = []
        for c in cols:
            v = lg.X[c].to_numpy(dtype=float)
            if np.nanstd(v) == 0:
                rs.append(0.0); continue
            r = spearmanr(v, yc, nan_policy="omit").statistic
            rs.append(abs(float(r)) if r is not None and np.isfinite(r) else 0.0)
        cols = [c for _, c in sorted(zip(rs, cols), key=lambda t: -t[0])][:MAX_STUMP_COLS]
    best = 0.0
    for c in cols:
        m = _pipe(DecisionTreeClassifier(max_depth=1, random_state=SEED))
        best = max(best, float(np.mean(lg._cv_accuracy(m, X=lg.X[[c]]))))
    return best


def family_spread(lg: LeakGuard) -> float:
    sc = {n: float(np.mean(lg._cv_accuracy(_families(SEED)[n])))
          for n in _families(SEED)}
    return sc["linear"] - max(sc["forest"], sc["boosting"])


METHODS = {"max_abs_corr": max_abs_corr,
           "linear_accuracy": linear_accuracy,
           "best_stump": best_stump,
           "family_spread": family_spread}


def auc(pos: list[float], neg: list[float]) -> float:
    """Probability a circular score outranks an honest one; ties count half."""
    if not pos or not neg:
        return float("nan")
    w = sum((1.0 if a > b else 0.5 if a == b else 0.0) for a in pos for b in neg)
    return w / (len(pos) * len(neg))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    scores = {m: {"circular": [], "honest": []} for m in METHODS}
    rows = []

    hdr = f"{'dataset':<20}" + "".join(f"{m[:14]:>17}" for m in METHODS)
    print(hdr); print("-" * len(hdr))

    for name, (X, y_h, note) in datasets().items():
        X = X.reset_index(drop=True)
        y_h = pd.Series(y_h).reset_index(drop=True)
        y_c, planted = circular_label(X)
        if y_c is None:
            print(f"{name:<20}  circular label not constructible; skipped")
            continue
        y_c = y_c.reset_index(drop=True)

        lg_c = LeakGuard(X, y_c.reset_index(drop=True), seeds=(SEED,))
        lg_h = LeakGuard(X, y_h, seeds=(SEED,))
        row = {"dataset": name, "n": int(len(X)), "p": int(X.shape[1])}
        cells = ""
        for m, fn in METHODS.items():
            try:
                sc, sh = fn(lg_c), fn(lg_h)
            except Exception as exc:                               # noqa: BLE001
                print(f"  {name}/{m} failed: {type(exc).__name__}")
                sc = sh = float("nan")
            scores[m]["circular"].append(sc)
            scores[m]["honest"].append(sh)
            row[m] = {"circular": round(sc, 4), "honest": round(sh, 4)}
            cells += f"{sc:>8.3f}/{sh:<8.3f}"
        rows.append(row)
        print(f"{name:<20}{cells}", flush=True)

    print("\n" + "=" * len(hdr))
    print("Separation AUC (circular vs honest across benchmarks), higher is better:\n")
    summary = {}
    for m in METHODS:
        pos = [v for v in scores[m]["circular"] if np.isfinite(v)]
        neg = [v for v in scores[m]["honest"] if np.isfinite(v)]
        a = auc(pos, neg)
        gap = float(np.mean(pos) - np.mean(neg)) if pos and neg else float("nan")
        summary[m] = {"separation_auc": round(a, 4),
                      "mean_circular": round(float(np.mean(pos)), 4),
                      "mean_honest": round(float(np.mean(neg)), 4),
                      "mean_gap": round(gap, 4), "n": len(pos)}
        print(f"  {m:<18} AUC {a:.3f}   circular {np.mean(pos):+.3f}  "
              f"honest {np.mean(neg):+.3f}  gap {gap:+.3f}")

    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "note": "threshold-free comparison; AUC is over one circular and "
                       "one honest score per benchmark. Privacy definitions "
                       "(DP, k-anonymity, membership inference) are deliberately "
                       "not baselines: they quantify individual re-identification, "
                       "not target leakage.",
               "summary": summary, "rows": rows}
    (OUT / "detector_baselines.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {(OUT / 'detector_baselines.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
