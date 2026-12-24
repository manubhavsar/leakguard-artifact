#!/usr/bin/env python3
"""Phase 63: the smallest leak the default rule detects.

Reviewers asked for a power curve. This plants a linear composite of k columns
in a feature matrix and adds noise to it before the tertile cut, so the share
of the label's variance the composite explains is

    R^2 = 1 / (1 + sigma^2),

where sigma is the noise standard deviation in units of the composite's own.
At sigma = 0 the label is the composite; at sigma = 3 the composite explains a
tenth of it. For each (n, p, k, sigma) the frozen default rule is run on fresh
draws and the detection rate is the share returning `fail`; `warn` is reported
separately. Features are Gaussian with moderate correlation (0.3, as in the
localisation cases), so this is a controlled curve, not a field estimate.

Run:  python scripts/phase63_power_curve.py [--workers 3] [--reps 8]
Writes outputs/phase63/power_curve.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys
import time
import warnings
from datetime import datetime, timezone
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard, tertiles                          # noqa: E402

OUT = ROOT / "outputs" / "phase63"
SIGMAS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
NS = [500, 1000, 2000]
PS = [10, 30, 60]
KS = [5]
K_EXTRA = [2, 10]           # a k-sweep at the middle size


def make(seed, n, p, k, sigma, corr=0.3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    base = rng.normal(size=(n, max(1, p // 4)))
    for j in range(p):
        X[:, j] = corr * base[:, j % base.shape[1]] + (1 - corr) * X[:, j]
    X = pd.DataFrame(X, columns=[f"f{j}" for j in range(p)])
    cols = list(rng.choice(X.columns, size=min(k, p), replace=False))
    Z = ((X[cols] - X[cols].mean()) / X[cols].std()).to_numpy()
    s = Z.sum(axis=1)
    if sigma > 0:
        s = s + rng.normal(scale=sigma * np.std(s), size=n)
    return X, tertiles(pd.Series(s), labels=("C0", "C1", "C2"))


def one(task):
    n, p, k, sigma, rep = task
    seed = 10_000 * rep + 97 * n + 13 * p + 7 * k + int(100 * sigma)
    X, y = make(seed, n, p, k, sigma)
    if y is None:
        return {"n": n, "p": p, "k": k, "sigma": sigma, "rep": rep, "verdict": "na"}
    t0 = time.time()
    lg = LeakGuard(X, y.reset_index(drop=True), seeds=(42,))
    lg.calibrated_spread()
    r = [x for x in lg.results if x.name == "calibrated_spread"][0]
    return {"n": n, "p": p, "k": k, "sigma": sigma, "rep": rep,
            "r2": round(1 / (1 + sigma ** 2), 4), "verdict": r.verdict,
            "ratio": r.numbers.get("ratio"), "seconds": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--reps", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(n, p, k, s, r) for n, p, k, s in itertools.product(NS, PS, KS, SIGMAS)
             for r in range(a.reps)]
    tasks += [(1000, 30, k, s, r) for k in K_EXTRA for s in SIGMAS for r in range(a.reps)]
    print(f"{len(tasks)} runs", flush=True)

    rows = []
    with Pool(a.workers) as pool:
        for row in pool.imap_unordered(one, tasks):
            rows.append(row)
            if len(rows) % 25 == 0:
                print(f"  {len(rows)}/{len(tasks)}", flush=True)
                (OUT / "power_curve.json").write_text(json.dumps({"rows": rows}, indent=2))

    d = pd.DataFrame([r for r in rows if r["verdict"] != "na"])
    d["fail"] = d.verdict.eq("fail")
    d["warn_or_fail"] = d.verdict.isin(["warn", "fail"])
    d["inconclusive"] = d.verdict.eq("inconclusive")
    grid = (d.groupby(["n", "p", "k", "sigma"])
              .agg(r2=("r2", "first"), fail=("fail", "mean"),
                   warn_or_fail=("warn_or_fail", "mean"),
                   inconclusive=("inconclusive", "mean"),
                   ratio_median=("ratio", "median"), runs=("fail", "size"))
              .reset_index())

    # smallest detectable leak: lowest R^2 at which detection reaches 80%
    mdl = []
    for (n, p, k), g in grid.groupby(["n", "p", "k"]):
        ok = g[g.fail >= 0.8]
        mdl.append({"n": n, "p": p, "k": k,
                    "min_r2_detected_80pct": float(ok.r2.min()) if len(ok) else None})

    print("\nfail rate by n, p (k=5) and explained variance R^2")
    k5 = grid[grid.k == 5]
    piv = k5.pivot_table(index=["n", "p"], columns="r2", values="fail")
    print(piv.round(2).to_string())
    print("\nsmallest R^2 detected in >= 80% of runs")
    for m in mdl:
        print(f"  n={m['n']:<5} p={m['p']:<3} k={m['k']:<3} {m['min_r2_detected_80pct']}")
    (OUT / "power_curve.json").write_text(json.dumps({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sigmas": SIGMAS, "reps": a.reps,
        "grid": grid.to_dict(orient="records"),
        "min_detectable": mdl,
        "median_seconds_per_run": float(d.seconds.median()),
        "rows": rows}, indent=2))
    print(f"\nwrote {(OUT / 'power_curve.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
