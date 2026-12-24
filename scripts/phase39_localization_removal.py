#!/usr/bin/env python3
"""Phase 39: localisation and removal at a sample size that supports a claim.

The earlier localisation result rested on five benchmarks, which is too few to
distinguish a working procedure from a lucky one. This runs the same procedure
over several hundred controlled cases where the planted columns are known
exactly, and reports the distribution rather than a point estimate.

Removal is also strengthened from a check on the detector's own statistic to a
causal intervention. Confirming that the spread disappears after dropping the
suspected columns is weak evidence: the spread is what the localiser optimised
against, so of course it falls. The question that matters to a practitioner is
whether the *cleaned feature set still predicts the honest target*. So each
case measures four quantities on identical folds:

  leaked      accuracy on the circular label with all features
  cleaned     accuracy on the circular label after removal
  honest_all  accuracy on the honest label with all features
  honest_cut  accuracy on the honest label after removal

A successful intervention drives `cleaned` toward chance while leaving
`honest_cut` close to `honest_all`. Removing the leak while destroying the
legitimate signal is a failure, and is reported as one.

Run:  python scripts/phase39_localization_removal.py [--cases 200]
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

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard, _families, tertiles               # noqa: E402

OUT = ROOT / "outputs" / "phase39"
SEED = 42


def build_case(rng, n, p, k, corr, noise, weighted):
    """Features, a circular label over k known columns, and an honest label."""
    X = rng.normal(size=(n, p))
    if corr > 0:
        base = rng.normal(size=(n, max(1, p // 4)))
        for j in range(p):
            X[:, j] = corr * base[:, j % base.shape[1]] + (1 - corr) * X[:, j]
    X = pd.DataFrame(X, columns=[f"f{j}" for j in range(p)])

    cols = list(rng.choice(X.columns, size=k, replace=False))
    Z = ((X[cols] - X[cols].mean()) / X[cols].std().replace(0, 1)).to_numpy()
    w = rng.uniform(0.3, 3.0, size=k) if weighted else np.ones(k)
    s = Z @ w
    if noise > 0:
        s = s + rng.normal(scale=noise * np.std(s), size=n)
    y_circ = tertiles(pd.Series(s), labels=("C0", "C1", "C2"))

    # an honest target that uses different columns, so removal should not erase it
    other = [c for c in X.columns if c not in set(cols)]
    wv = rng.normal(size=len(other))
    h = X[other].to_numpy() @ wv + rng.normal(scale=2.0, size=n)
    y_hon = tertiles(pd.Series(h), labels=("C0", "C1", "C2"))
    return X, y_circ, y_hon, cols


def acc(X, y, seed=SEED):
    lg = LeakGuard(X.reset_index(drop=True), pd.Series(y).reset_index(drop=True),
                   seeds=(seed,))
    return float(np.mean(lg._cv_accuracy(_families(seed)["linear"])))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=200)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "localization_removal.json"

    rng0 = np.random.default_rng(SEED)
    grid = []
    for _ in range(args.cases):
        grid.append(dict(
            n=int(rng0.choice([600, 1200, 2000])),
            p=int(rng0.choice([15, 30, 60])),
            k=int(rng0.choice([2, 3, 4, 5, 8, 12])),
            corr=float(rng0.choice([0.0, 0.3, 0.6])),
            noise=float(rng0.choice([0.0, 0.3, 0.7])),
            weighted=bool(rng0.choice([False, True]))))

    rows = []
    print(f"{'#':>4}{'k':>3}{'p':>4}{'rec':>7}{'prec':>7}{'R@k':>7}"
          f"{'leaked':>8}{'clean':>8}{'hon_all':>8}{'hon_cut':>8}")
    print("-" * 70)

    for i, cfg in enumerate(grid, 1):
        t0 = time.time()
        rng = np.random.default_rng(SEED + i)
        X, yc, yh, planted = build_case(rng, **cfg)
        if yc is None or yh is None:
            continue
        try:
            lg = LeakGuard(X, pd.Series(yc).reset_index(drop=True), seeds=(SEED,))
            lg.localize_leak()
            loc = [r for r in lg.results if r.name == "localize_leak"][0]
            suspects = loc.numbers["suspects"]
            ranking = [d["feature"] for d in loc.numbers["ranking"]]

            P, S = set(planted), set(suspects)
            hit = P & S
            recall = len(hit) / len(P)
            prec = len(hit) / max(len(S), 1)
            rec_at_k = len(P & set(ranking[:len(P)])) / len(P)
            exact = int(P == S)

            keep = [c for c in X.columns if c not in S]
            if not keep:
                continue
            leaked = acc(X, yc)
            cleaned = acc(X[keep], yc)
            hon_all = acc(X, yh)
            hon_cut = acc(X[keep], yh)
        except Exception as exc:                                   # noqa: BLE001
            print(f"  case {i} failed: {type(exc).__name__}")
            continue

        rows.append({**cfg, "planted": planted, "suspects": suspects,
                     "recall": round(recall, 4), "precision": round(prec, 4),
                     "recall_at_k": round(rec_at_k, 4), "exact_set": exact,
                     "n_false_selected": len(S - P),
                     "acc_leaked": round(leaked, 4), "acc_cleaned": round(cleaned, 4),
                     "acc_honest_all": round(hon_all, 4),
                     "acc_honest_cut": round(hon_cut, 4),
                     "seconds": round(time.time() - t0, 1)})
        print(f"{i:>4}{cfg['k']:>3}{cfg['p']:>4}{recall:>7.2f}{prec:>7.2f}"
              f"{rec_at_k:>7.2f}{leaked:>8.3f}{cleaned:>8.3f}"
              f"{hon_all:>8.3f}{hon_cut:>8.3f}", flush=True)

        if i % 10 == 0 or i == len(grid):
            dest.write_text(json.dumps({
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "n_cases": len(rows), "rows": rows}, indent=2))

    if not rows:
        print("no cases completed"); return 1
    d = pd.DataFrame(rows)
    print("\n" + "=" * 70)
    print(f"  cases                      : {len(d)}")
    for m in ("recall", "precision", "recall_at_k"):
        print(f"  {m:<26}: mean {d[m].mean():.3f}  median {d[m].median():.3f}"
              f"  IQR [{d[m].quantile(.25):.2f}, {d[m].quantile(.75):.2f}]")
    print(f"  exact set recovered        : {d.exact_set.sum()}/{len(d)}")
    print(f"  mean false columns selected: {d.n_false_selected.mean():.2f}")
    print(f"\n  leak accuracy   {d.acc_leaked.mean():.3f} -> {d.acc_cleaned.mean():.3f}"
          f"   (drop {d.acc_leaked.mean()-d.acc_cleaned.mean():+.3f})")
    print(f"  honest accuracy {d.acc_honest_all.mean():.3f} -> {d.acc_honest_cut.mean():.3f}"
          f"   (cost {d.acc_honest_all.mean()-d.acc_honest_cut.mean():+.3f})")
    good = ((d.acc_leaked - d.acc_cleaned) > 0.1) & ((d.acc_honest_all - d.acc_honest_cut) < 0.05)
    print(f"  removed leak AND kept honest signal: {good.sum()}/{len(d)}")
    print(f"  by leak size k:")
    for k, g in d.groupby("k"):
        print(f"    k={k:<3} recall {g.recall.mean():.2f}  prec {g.precision.mean():.2f}"
              f"  leak drop {(g.acc_leaked-g.acc_cleaned).mean():+.3f}  n={len(g)}")

    dest.write_text(json.dumps({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_cases": len(rows),
        "summary": {m: {"mean": round(float(d[m].mean()), 4),
                        "median": round(float(d[m].median()), 4)}
                    for m in ("recall", "precision", "recall_at_k")},
        "exact_set_recovered": int(d.exact_set.sum()),
        "removed_leak_kept_signal": int(good.sum()),
        "rows": rows}, indent=2))
    print(f"\nwrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
