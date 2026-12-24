#!/usr/bin/env python3
"""Phase 44: is the composite screen actually better, across every regime?

The evidence so far says no single statistic dominates. A marginal screen owns
narrow leaks and collapses on wide ones; the family spread does the reverse;
neither sees a deterministic nonlinear target. The composite calibrates all
three against the same known-circular anchor and reports the strongest.

The claim to test is not that it wins on average. Averages hide exactly the
failure that matters, because a screen that is excellent on half the regimes
and inverted on the other half can post a respectable mean while being useless
to someone who does not know which half they are in. The claim is that it is
never much worse than the best available statistic in any regime, and much
better in the regimes where the alternatives invert.

Scoring is the margin between the circular and honest score for the same
generator, so every statistic is judged on separation rather than on level.
Honest conditions are included and must stay quiet: a composite that fires on
everything would score perfectly on separation and be worthless.

Run:  python scripts/phase44_composite_vs_all.py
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

OUT = ROOT / "outputs" / "phase44"
N, P = 1500, 40
SEEDS = (42, 43)


def make_X(rng):
    return pd.DataFrame(rng.normal(size=(N, P)),
                        columns=[f"f{j}" for j in range(P)])


def make_y(kind, X, rng, k):
    cols = list(rng.choice(X.columns, size=min(k, X.shape[1]), replace=False))
    Z = ((X[cols] - X[cols].mean()) / X[cols].std().replace(0, 1)).fillna(0).to_numpy()
    if kind == "narrow":       v = Z[:, 0]
    elif kind == "equal":      v = Z.sum(axis=1)
    elif kind == "weighted":   v = Z @ rng.uniform(0.2, 3.0, size=Z.shape[1])
    elif kind == "noisy":      v = Z.sum(axis=1) + rng.normal(scale=1.0, size=N)
    elif kind == "quadratic":  v = (Z ** 2).sum(axis=1)
    elif kind == "interaction":
        v = sum(Z[:, i] * Z[:, j] for i in range(Z.shape[1])
                for j in range(i + 1, Z.shape[1])) if Z.shape[1] > 1 else Z[:, 0]
    elif kind == "honest_linear":
        v = X.to_numpy() @ rng.normal(size=P) + rng.normal(scale=2.0, size=N)
    elif kind == "honest_indep":
        v = rng.normal(size=N)
    else: raise ValueError(kind)
    return tertiles(pd.Series(v))


def stat_marginal(X, y):
    yc = pd.Categorical(y).codes.astype(float); best = 0.0
    for c in X.columns:
        v = X[c].to_numpy(dtype=float)
        if np.nanstd(v) == 0: continue
        r = spearmanr(v, yc, nan_policy="omit").statistic
        if r is not None and np.isfinite(r): best = max(best, abs(float(r)))
    return best


def stat_spread_max(X, y, sd):
    lg = LeakGuard(X, pd.Series(y).reset_index(drop=True), seeds=(sd,))
    f = _families(sd)
    a = {kk: float(np.mean(lg._cv_accuracy(f[kk]))) for kk in f}
    return a["linear"] - max(a["forest"], a["boosting"])


def stat_spread_forest(X, y, sd):
    lg = LeakGuard(X, pd.Series(y).reset_index(drop=True), seeds=(sd,))
    f = _families(sd)
    a = {kk: float(np.mean(lg._cv_accuracy(f[kk]))) for kk in ("linear", "forest")}
    return a["linear"] - a["forest"]


def stat_composite(X, y, sd):
    lg = LeakGuard(X, pd.Series(y).reset_index(drop=True), seeds=(sd,))
    lg.composite_screen()
    r = [x for x in lg.results if x.name == "composite_screen"][0]
    return r.numbers.get("score", float("nan")) if r.numbers else float("nan"), r.verdict


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    grid = ([("narrow", 1), ("equal", 2), ("equal", 5), ("equal", 10),
             ("equal", 20), ("weighted", 10), ("noisy", 8),
             ("quadratic", 5), ("interaction", 4)])
    honest = [("honest_indep", 5), ("honest_linear", 5)]
    rows = []

    print(f"n={N} p={P}, {len(SEEDS)} seeds. Margin = circular - honest score.")
    print(f"{'regime':<18}{'marginal':>10}{'spr_max':>10}{'spr_forest':>12}"
          f"{'COMPOSITE':>11}   best")
    print("-" * 74)

    for kind, k in grid:
        m, sm, sf, cp = [], [], [], []
        t0 = time.time()
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            X = make_X(rng)
            yc = make_y(kind, X, rng, k)
            yh = make_y("honest_linear", X, np.random.default_rng(sd + 900), k)
            if yc is None or yh is None: continue
            m.append(stat_marginal(X, yc) - stat_marginal(X, yh))
            sm.append(stat_spread_max(X, yc, sd) - stat_spread_max(X, yh, sd))
            sf.append(stat_spread_forest(X, yc, sd) - stat_spread_forest(X, yh, sd))
            a, _ = stat_composite(X, yc, sd); b, _ = stat_composite(X, yh, sd)
            cp.append((a if np.isfinite(a) else 0) - (b if np.isfinite(b) else 0))
        if not m: continue
        vals = {"marginal": float(np.mean(m)), "spread_max": float(np.mean(sm)),
                "spread_forest": float(np.mean(sf)), "composite": float(np.mean(cp))}
        best = max(vals, key=vals.get)
        rows.append({"regime": f"{kind}(k={k})", **{kk: round(v, 4) for kk, v in vals.items()},
                     "best": best, "seconds": round(time.time() - t0, 1)})
        print(f"{kind+'(k='+str(k)+')':<18}{vals['marginal']:>+10.3f}"
              f"{vals['spread_max']:>+10.3f}{vals['spread_forest']:>+12.3f}"
              f"{vals['composite']:>+11.3f}   {best}", flush=True)
        (OUT / "composite_vs_all.json").write_text(json.dumps(
            {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
             "n": N, "p": P, "rows": rows}, indent=2))

    print("\n  honest controls (composite must stay quiet):")
    for kind, k in honest:
        vs = []
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            X = make_X(rng); y = make_y(kind, X, rng, k)
            if y is None: continue
            _, v = stat_composite(X, y, sd); vs.append(v)
        print(f"    {kind:<16} {'/'.join(vs)}", flush=True)
        rows.append({"regime": kind, "control_verdicts": vs})

    dec = [r for r in rows if "best" in r]
    wins = sum(1 for r in dec if r["best"] == "composite")
    never_worst = sum(1 for r in dec
                      if r["composite"] >= min(r["marginal"], r["spread_max"],
                                               r["spread_forest"]))
    print("\n" + "=" * 74)
    print(f"  regimes where composite is best      : {wins}/{len(dec)}")
    print(f"  regimes where it is not the worst    : {never_worst}/{len(dec)}")
    print(f"  regimes where a single stat inverts  : "
          f"{sum(1 for r in dec if min(r['marginal'], r['spread_max']) < 0)}/{len(dec)}")
    (OUT / "composite_vs_all.json").write_text(json.dumps(
        {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
         "n": N, "p": P, "composite_best_in": f"{wins}/{len(dec)}",
         "rows": rows}, indent=2))
    print(f"\nwrote {(OUT / 'composite_vs_all.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
