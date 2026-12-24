#!/usr/bin/env python3
"""Phase 20b: locate the transition in leak complexity.

The envelope sweep returned an unusually clean answer: dimensionality and
sample size had no effect on detection (50% at every level), while leak
complexity decided it completely -- 0% at k=3, 100% at k=10. That was not the
predicted result. The stated hypothesis was that trees approximate linear
functions better as n grows and as p offers more reconstruction routes; both
were wrong.

The mechanism that does fit: a sum over 3 features is low-dimensional
structure a tree carves with a handful of axis-aligned splits, so no family
gains an edge and the spread vanishes. A sum over 10 is genuinely
high-dimensional linear structure that axis-aligned splits approximate badly,
so the linear model pulls away.

Two things follow that the coarse sweep cannot answer. Where between 3 and 10
does the transition sit, and is it really independent of p? This sweeps k
finely and crosses it with p to check for interaction.

The practical reading matters for how the screen should be described: if the
detector needs a many-feature composite, it is complementary to reading the
label definition rather than a replacement for it. A 3-feature recipe is
visible to a careful reader; a 12-feature one is not.

Run:  python scripts/phase20b_leak_complexity.py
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
LEAK_K = [2, 3, 4, 5, 6, 8, 10, 15, 20]
N_FEATURES = [30, 100]
N = 2000
SEED = 42


def circular(X: pd.DataFrame, k: int, seed: int):
    rng = np.random.default_rng(seed)
    cols = list(rng.choice(X.columns, size=min(k, X.shape[1]), replace=False))
    z = (X[cols] - X[cols].mean()) / X[cols].std().replace(0, 1)
    return tertiles(z.sum(axis=1).fillna(0.0))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    grid = list(itertools.product(N_FEATURES, LEAK_K))
    print(f"n={N} fixed; sweeping k x p over {len(grid)} cells\n", flush=True)

    for i, (p, k) in enumerate(grid, 1):
        Xs, ys = make_classification(
            n_samples=N, n_features=p, n_informative=max(2, min(p // 3, 10)),
            n_redundant=max(1, p // 10), n_classes=3, random_state=SEED)
        X = pd.DataFrame(Xs, columns=[f"f{j}" for j in range(p)])
        y_circ = circular(X, k, SEED)
        if y_circ is None:
            print(f"  p={p} k={k}: circular label not constructible", flush=True)
            continue
        c = LeakGuard(X, y_circ, seeds=(SEED,)).calibrated_spread().results[0]
        h = LeakGuard(X, pd.Series(ys).astype(str),
                      seeds=(SEED,)).calibrated_spread().results[0]
        cr = c.numbers.get("ratio", float("nan"))
        hr = h.numbers.get("ratio", float("nan"))
        raw = LeakGuard(X, y_circ, seeds=(SEED,)).model_family_spread().results[0]
        det = (c.verdict == "fail") and (h.verdict == "pass")
        rows.append({"p": p, "leak_k": k,
                     "circular_ratio": round(float(cr), 4),
                     "honest_ratio": round(float(hr), 4),
                     "circular_raw_spread": raw.numbers.get(
                         "spread_linear_minus_flexible"),
                     "circular_verdict": c.verdict,
                     "honest_verdict": h.verdict, "detected": bool(det)})
        print(f"  [{i:2d}/{len(grid)}] p={p:<4} k={k:<3} raw spread "
              f"{raw.numbers.get('spread_linear_minus_flexible'):+.4f}  "
              f"circ ratio {cr:+.2f}  {'DETECTED' if det else 'missed'}",
              flush=True)

    df = pd.DataFrame(rows)
    print("\n" + "=" * 66)
    print("detection by leak complexity k (averaged over p):")
    for k, r in df.groupby("leak_k")["detected"].mean().items():
        marker = "  <-- transition" if 0 < r < 1 else ""
        print(f"    k={k:<4} {100*r:5.1f}%{marker}")
    print("\ndetection by dimensionality p (averaged over k):")
    for p, r in df.groupby("p")["detected"].mean().items():
        print(f"    p={p:<4} {100*r:5.1f}%")

    det_k = sorted(df[df.detected].leak_k.unique())
    miss_k = sorted(df[~df.detected].leak_k.unique())
    print(f"\ndetected at k in {det_k}")
    print(f"missed   at k in {miss_k}")

    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "n_samples": N, "grid": {"leak_k": LEAK_K, "p": N_FEATURES},
               "rate_by_k": {str(k): float(v) for k, v in
                             df.groupby("leak_k")["detected"].mean().items()},
               "rate_by_p": {str(k): float(v) for k, v in
                             df.groupby("p")["detected"].mean().items()},
               "detected_k": [int(x) for x in det_k],
               "missed_k": [int(x) for x in miss_k],
               "cells": rows}
    (OUT / "leak_complexity.json").write_text(json.dumps(payload, indent=2))
    df.to_csv(OUT / "leak_complexity.csv", index=False)
    print(f"\nwrote {(OUT / 'leak_complexity.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
