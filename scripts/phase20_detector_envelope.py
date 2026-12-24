#!/usr/bin/env python3
"""Phase 20: where does the leakage detector work, and where does it stop?

Phase 19 found one clean failure -- digits, 61 sparse pixel features -- and
offered a plausible story: when a linear composite is equally easy for trees,
no model family gains an edge and the signal disappears. A story is not a
boundary. This maps one.

The detector's premise is a gap in inductive bias: a linear model should
recover a linear leak more easily than a flexible one. Three things plausibly
close that gap, and each is a knob on synthetic data where ground truth is
exact:

  dimensionality   more features means more ways for a tree to reconstruct a
                   sum, and more room for it to overfit its way there
  sample size      trees approximate linear functions better with more rows,
                   so the linear advantage should erode as n grows
  leak complexity  a sum over 3 features is a simpler target than over 20

Sweeping these gives an operating envelope: the regions where a positive
result means something, and the regions where silence from the detector is
uninformative rather than reassuring. Reporting the second is the point --
a screen whose blind spots are unknown cannot be trusted when it stays quiet.

Run:  python scripts/phase20_detector_envelope.py
"""
from __future__ import annotations

import itertools
import json
import pathlib
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard, tertiles  # noqa: E402

OUT = ROOT / "outputs" / "phase20"

N_SAMPLES = [500, 2000, 5000]
N_FEATURES = [10, 30, 100]
LEAK_K = [3, 10]
SEED = 42


def circular(X: pd.DataFrame, k: int, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    cols = list(rng.choice(X.columns, size=min(k, X.shape[1]), replace=False))
    z = (X[cols] - X[cols].mean()) / X[cols].std().replace(0, 1)
    return tertiles(z.sum(axis=1).fillna(0.0))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    grid = list(itertools.product(N_SAMPLES, N_FEATURES, LEAK_K))
    print(f"sweeping {len(grid)} cells: n x p x leak-k\n")

    for i, (n, p, k) in enumerate(grid, 1):
        Xs, ys = make_classification(
            n_samples=n, n_features=p,
            n_informative=max(2, min(p // 3, 10)),
            n_redundant=max(1, p // 10), n_classes=3,
            random_state=SEED)
        X = pd.DataFrame(Xs, columns=[f"f{j}" for j in range(p)])
        y_honest = pd.Series(ys).astype(str)
        y_circ = circular(X, k, SEED)

        h = LeakGuard(X, y_honest, seeds=(SEED,)).calibrated_spread().results[0]
        c = LeakGuard(X, y_circ, seeds=(SEED,)).calibrated_spread().results[0]
        hr = h.numbers.get("ratio", float("nan"))
        cr = c.numbers.get("ratio", float("nan"))
        detected = (c.verdict == "fail") and (h.verdict == "pass")

        rows.append({"n": n, "p": p, "leak_k": k,
                     "honest_ratio": round(float(hr), 4),
                     "circular_ratio": round(float(cr), 4),
                     "honest_verdict": h.verdict, "circular_verdict": c.verdict,
                     "anchor_spread": c.numbers.get("anchor_spread"),
                     "detected": bool(detected)})
        print(f"  [{i:2d}/{len(grid)}] n={n:<5} p={p:<4} k={k:<3} "
              f"honest {hr:+.2f}  circular {cr:+.2f}  "
              f"{'DETECTED' if detected else 'missed'}")

    df = pd.DataFrame(rows)
    print("\n" + "=" * 64)
    print(f"detected in {int(df.detected.sum())}/{len(df)} cells\n")
    for key, label in (("p", "dimensionality"), ("n", "sample size"),
                       ("leak_k", "leak complexity")):
        rate = df.groupby(key)["detected"].mean()
        print(f"detection rate by {label}:")
        for v, r in rate.items():
            print(f"    {key}={v:<6} {100*r:5.1f}%")
        print()

    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "grid": {"n_samples": N_SAMPLES, "n_features": N_FEATURES,
                        "leak_k": LEAK_K},
               "n_cells": len(df), "n_detected": int(df.detected.sum()),
               "rate_by_p": {str(k): float(v) for k, v in
                             df.groupby("p")["detected"].mean().items()},
               "rate_by_n": {str(k): float(v) for k, v in
                             df.groupby("n")["detected"].mean().items()},
               "rate_by_leak_k": {str(k): float(v) for k, v in
                                  df.groupby("leak_k")["detected"].mean().items()},
               "cells": rows}
    (OUT / "detector_envelope.json").write_text(json.dumps(payload, indent=2))
    df.to_csv(OUT / "detector_envelope.csv", index=False)
    print(f"wrote {(OUT / 'detector_envelope.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
