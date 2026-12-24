#!/usr/bin/env python3
"""Phase 41: where does a marginal screen fail and the family spread survive?

Phase 38 gave an uncomfortable result. Over the 71-benchmark suite, the
strongest single-feature correlation separated circular from honest labels at
0.851 AUC against 0.807 for the model-family spread. The simplest screen
available beat ours.

That comparison used one leak shape: an equal-weight sum of five columns. It is
the most favourable case a marginal screen can be handed, because each of the
five constituents is individually well correlated with the target. It says
little about the shapes a marginal screen should struggle with.

This measures the boundary directly, sweeping the two properties that should
govern it:

  breadth    a composite over k columns spreads the signal thinner as k grows.
             At k=1 the constituent IS the label; by k=40 each column carries
             a small fraction and marginal correlation should decay towards
             noise while the joint linear structure stays perfect.

  shape      a nonlinear rule -- squares, pairwise products, sign parity --
             can determine the label completely while leaving every marginal
             correlation near zero.

If the marginal screen wins everywhere, the extra machinery is not justified
and the paper should say so. If it wins only on narrow equal-weight leaks, the
regimes are complementary and both belong in a screening protocol.

Run:  python scripts/phase41_regime_analysis.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard, _families, tertiles               # noqa: E402

OUT = ROOT / "outputs" / "phase41"
SEED = 42
N, P = 2000, 50
SEEDS = (42, 43, 44)


def make_X(n, p, rng):
    return pd.DataFrame(rng.normal(size=(n, p)),
                        columns=[f"f{j}" for j in range(p)])


def make_y(kind, X, rng, k):
    cols = list(rng.choice(X.columns, size=min(k, X.shape[1]), replace=False))
    Z = ((X[cols] - X[cols].mean()) / X[cols].std().replace(0, 1)).fillna(0).to_numpy()
    if kind == "equal":
        v = Z.sum(axis=1)
    elif kind == "weighted":
        v = Z @ rng.uniform(0.2, 3.0, size=Z.shape[1])
    elif kind == "quadratic":
        v = (Z ** 2).sum(axis=1)
    elif kind == "interaction":
        v = sum(Z[:, i] * Z[:, j] for i in range(Z.shape[1])
                for j in range(i + 1, Z.shape[1])) if Z.shape[1] > 1 else Z[:, 0]
    elif kind == "xor":
        v = np.prod(np.sign(Z), axis=1) * np.abs(Z).sum(axis=1)
    elif kind == "honest":
        w = rng.normal(size=X.shape[1])
        v = X.to_numpy() @ w + rng.normal(scale=2.0, size=len(X))
    else:
        raise ValueError(kind)
    return tertiles(pd.Series(v)), cols


def max_corr(X, y):
    yc = pd.Categorical(y).codes.astype(float)
    best = 0.0
    for c in X.columns:
        v = X[c].to_numpy(dtype=float)
        if np.nanstd(v) == 0:
            continue
        r = spearmanr(v, yc, nan_policy="omit").statistic
        if r is not None and np.isfinite(r):
            best = max(best, abs(float(r)))
    return best


def spread(X, y, seed):
    lg = LeakGuard(X, pd.Series(y).reset_index(drop=True), seeds=(seed,))
    fam = _families(seed)
    a = {kk: float(np.mean(lg._cv_accuracy(fam[kk]))) for kk in fam}
    return a["linear"] - max(a["forest"], a["boosting"])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "regime_analysis.json"
    rows = []

    grid = ([("equal", k) for k in (1, 2, 5, 10, 20, 40)] +
            [("weighted", k) for k in (5, 20, 40)] +
            [("quadratic", 5), ("interaction", 4), ("xor", 4)])

    print(f"n={N} p={P}, {len(SEEDS)} seeds; honest baseline scored each time")
    print(f"{'shape':<14}{'k':>4}{'corr(circ)':>12}{'corr(hon)':>11}"
          f"{'spr(circ)':>11}{'spr(hon)':>10}   winner")
    print("-" * 76)

    for kind, k in grid:
        cc, ch, sc, sh = [], [], [], []
        t0 = time.time()
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            X = make_X(N, P, rng)
            yc, _ = make_y(kind, X, rng, k)
            yh, _ = make_y("honest", X, np.random.default_rng(sd + 500), k)
            if yc is None or yh is None:
                continue
            cc.append(max_corr(X, yc)); ch.append(max_corr(X, yh))
            sc.append(spread(X, yc, sd)); sh.append(spread(X, yh, sd))
        if not cc:
            continue
        # margin: how far the circular score sits above the honest one
        corr_margin = float(np.mean(cc) - np.mean(ch))
        spr_margin = float(np.mean(sc) - np.mean(sh))
        win = ("correlation" if corr_margin > 0.15 and corr_margin > spr_margin * 2
               else "spread" if spr_margin > 0.05 and spr_margin > corr_margin
               else "both" if corr_margin > 0.15 and spr_margin > 0.05
               else "neither")
        rows.append({"shape": kind, "k": k,
                     "corr_circular": round(float(np.mean(cc)), 4),
                     "corr_honest": round(float(np.mean(ch)), 4),
                     "corr_margin": round(corr_margin, 4),
                     "spread_circular": round(float(np.mean(sc)), 4),
                     "spread_honest": round(float(np.mean(sh)), 4),
                     "spread_margin": round(spr_margin, 4),
                     "winner": win, "seconds": round(time.time() - t0, 1)})
        print(f"{kind:<14}{k:>4}{np.mean(cc):>12.3f}{np.mean(ch):>11.3f}"
              f"{np.mean(sc):>+11.3f}{np.mean(sh):>+10.3f}   {win}", flush=True)
        dest.write_text(json.dumps({
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "n": N, "p": P, "rows": rows}, indent=2))

    print("\n" + "=" * 76)
    for w in ("correlation", "spread", "both", "neither"):
        sel = [f"{r['shape']}(k={r['k']})" for r in rows if r["winner"] == w]
        print(f"  {w:<12}: {sel or '-'}")
    print(f"\nwrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
