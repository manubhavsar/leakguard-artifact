#!/usr/bin/env python3
"""Phase 37: what the screen detects, what it misses, and what it must not flag.

Every positive result so far comes from one leakage recipe -- z-score five
columns, sum, cut at tertiles -- which is close to the structure the detector
looks for. The obvious objection is that we planted exactly what we detect. This
experiment answers it by generating labels across a grid of mechanisms, most of
which the detector was never designed for, and by including honest labels that
are *genuinely predictable* from the features.

That last group is the scientifically important one. A screen seeing only X and
y cannot know whether a predictable relationship reflects a real outcome or an
invented one. If a legitimately linear outcome trips the detector, the method
does not distinguish leakage from ordinary predictability, and the paper must
say so. This measures that directly.

Label families
--------------
  honest_independent   y drawn independently of X. Nothing to find.
  honest_linear        y = w.X + noise, binned. A real, legitimately linear
                       outcome -- the hard negative.
  honest_nonlinear     y = smooth nonlinear function of X + noise, binned.
  circular_linear      y built as an equal-weight z-sum of k columns.
  circular_weighted    ... with unequal random weights.
  circular_noisy       ... with noise added before binning.
  circular_quadratic   y from squared terms.
  circular_interaction y from pairwise products.
  circular_xor         y from a sign-parity rule: adversarial by construction.
  partial_lambda       y = (1-L).honest + L.circular, sweeping L.

Everything is frozen: thresholds are the committed values in leakguard.py, and
no condition is dropped for producing an inconvenient verdict.

Run:  python scripts/phase37_operating_envelope.py [--fast]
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
from leakguard import LeakGuard, tertiles                          # noqa: E402

OUT = ROOT / "outputs" / "phase37"
SEED = 42


def make_X(n, p, rng, corr=0.0):
    """Feature matrix, optionally with correlated blocks."""
    X = rng.normal(size=(n, p))
    if corr > 0:
        base = rng.normal(size=(n, max(1, p // 4)))
        for j in range(p):
            X[:, j] = corr * base[:, j % base.shape[1]] + (1 - corr) * X[:, j]
    return pd.DataFrame(X, columns=[f"f{j}" for j in range(p)])


def _bin(v):
    return tertiles(pd.Series(v), labels=("C0", "C1", "C2"))


def make_label(kind, X, rng, k=5, lam=1.0, noise=0.0):
    """Returns (y, planted_columns). Planted is empty for honest labels."""
    n, p = X.shape
    cols = list(rng.choice(X.columns, size=min(k, p), replace=False))
    Z = ((X[cols] - X[cols].mean()) / X[cols].std().replace(0, 1)).to_numpy()

    if kind == "honest_independent":
        return _bin(rng.normal(size=n)), []
    if kind == "honest_linear":
        # a real outcome that genuinely depends linearly on the features
        w = rng.normal(size=p)
        s = X.to_numpy() @ w + rng.normal(scale=2.0, size=n)
        return _bin(s), []
    if kind == "honest_nonlinear":
        w = rng.normal(size=p)
        s = np.tanh(X.to_numpy() @ w) + rng.normal(scale=1.0, size=n)
        return _bin(s), []

    if kind == "circular_linear":
        s = Z.sum(axis=1)
    elif kind == "circular_weighted":
        s = Z @ rng.uniform(0.2, 3.0, size=Z.shape[1])
    elif kind == "circular_noisy":
        s = Z.sum(axis=1) + rng.normal(scale=noise or 1.0, size=n)
    elif kind == "circular_quadratic":
        s = (Z ** 2).sum(axis=1)
    elif kind == "circular_interaction":
        s = sum(Z[:, i] * Z[:, j] for i in range(Z.shape[1])
                for j in range(i + 1, Z.shape[1]))
    elif kind == "circular_xor":
        s = np.prod(np.sign(Z), axis=1) * np.abs(Z).sum(axis=1)
    elif kind == "partial":
        w = rng.normal(size=p)
        honest = X.to_numpy() @ w + rng.normal(scale=2.0, size=n)
        honest = (honest - honest.mean()) / (honest.std() or 1)
        circ = Z.sum(axis=1)
        circ = (circ - circ.mean()) / (circ.std() or 1)
        s = (1 - lam) * honest + lam * circ
    else:
        raise ValueError(kind)
    return _bin(s), cols


def screen(X, y, seed=SEED):
    lg = LeakGuard(X.reset_index(drop=True), pd.Series(y).reset_index(drop=True),
                   seeds=(seed,))
    lg.model_family_spread()
    lg.calibrated_spread()
    v = {r.name: r for r in lg.results}
    raw = v["model_family_spread"]
    cal = v["calibrated_spread"]
    return {"raw_verdict": raw.verdict,
            "raw_spread": raw.numbers.get("spread_linear_minus_flexible"),
            "verdict": cal.verdict,
            "ratio": cal.numbers.get("ratio"),
            "anchor": cal.numbers.get("anchor_spread")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "operating_envelope.json"

    n, p = (1200, 30) if args.fast else (2000, 40)
    seeds = (SEED,) if args.fast else (SEED, SEED + 1)
    rows = []

    conditions = []
    # label families at fixed k
    for kind in ("honest_independent", "honest_linear", "honest_nonlinear",
                 "circular_linear", "circular_weighted", "circular_noisy",
                 "circular_quadratic", "circular_interaction", "circular_xor"):
        conditions.append(dict(kind=kind, k=5, lam=1.0))
    # leak complexity
    for k in (1, 2, 3, 4, 8, 15):
        conditions.append(dict(kind="circular_linear", k=k, lam=1.0))
    # contamination strength
    for lam in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        conditions.append(dict(kind="partial", k=5, lam=lam))

    print(f"n={n} p={p} seeds={len(seeds)}  conditions={len(conditions)}")
    print(f"{'condition':<24}{'k':>3}{'lam':>6}{'ratio':>9}{'verdict':>15}{'flag':>6}")
    print("-" * 68)

    for cfg in conditions:
        vals, verdicts = [], []
        t0 = time.time()
        for sd in seeds:
            rng = np.random.default_rng(sd)
            X = make_X(n, p, rng)
            y, planted = make_label(cfg["kind"], X, rng, k=cfg["k"], lam=cfg["lam"])
            if y is None:
                continue
            r = screen(X, y, seed=sd)
            vals.append(r["ratio"] if r["ratio"] is not None else float("nan"))
            verdicts.append(r["verdict"])
        if not verdicts:
            continue
        flagged = sum(v == "fail" for v in verdicts)
        mean_ratio = float(np.nanmean(vals)) if vals else float("nan")
        is_honest = cfg["kind"].startswith("honest") or (
            cfg["kind"] == "partial" and cfg["lam"] == 0.0)
        rows.append({**cfg, "n": n, "p": p,
                     "mean_ratio": None if np.isnan(mean_ratio) else round(mean_ratio, 4),
                     "verdicts": verdicts,
                     "n_fail": flagged, "n_runs": len(verdicts),
                     "is_honest": bool(is_honest),
                     "seconds": round(time.time() - t0, 1)})
        rr = "n/a" if np.isnan(mean_ratio) else f"{mean_ratio:+.3f}"
        print(f"{cfg['kind']:<24}{cfg['k']:>3}{cfg['lam']:>6.2f}{rr:>9}"
              f"{'/'.join(verdicts):>15}{flagged}/{len(verdicts):>4}", flush=True)
        dest.write_text(json.dumps({
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "note": "Thresholds frozen at committed values. Honest labels "
                    "include a genuinely linear outcome, which is the hard "
                    "negative: a screen that flags it cannot distinguish "
                    "leakage from ordinary linear predictability.",
            "n": n, "p": p, "rows": rows}, indent=2))

    hon = [r for r in rows if r["is_honest"]]
    circ = [r for r in rows if not r["is_honest"]]
    fp = sum(r["n_fail"] for r in hon); fpn = sum(r["n_runs"] for r in hon)
    tp = sum(r["n_fail"] for r in circ); tpn = sum(r["n_runs"] for r in circ)
    print("\n" + "=" * 68)
    print(f"  honest conditions   : {fp}/{fpn} flagged  (false positives)")
    print(f"  circular conditions : {tp}/{tpn} flagged  (detections)")
    hl = [r for r in rows if r["kind"] == "honest_linear"]
    if hl:
        print(f"  HARD NEGATIVE (honest_linear): {sum(r['n_fail'] for r in hl)}"
              f"/{sum(r['n_runs'] for r in hl)} flagged, mean ratio "
              f"{hl[0]['mean_ratio']}")
    print(f"\nwrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
