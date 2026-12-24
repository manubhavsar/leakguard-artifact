#!/usr/bin/env python3
"""Phase 65: the Deepchecks feature-label check as a baseline.

A reviewer pointed out that Deepchecks (Chorev et al., 2022) does examine the
relation between X and y: its Feature-Label Correlation check computes the
Predictive Power Score (PPS) of every feature for the label and fails when any
feature exceeds 0.8. This scores that check on the same constructed/published
pairs as the other baselines, so it can be placed in the comparison table.

PPS follows the ppscore definition (Wetschoreck, 2020) that Deepchecks uses: a
decision tree on the single feature, 4-fold cross-validated weighted F1, scaled
as (F1 - baseline) / (1 - baseline) and floored at 0, where the baseline is the
better of always predicting the majority class and predicting a shuffled copy
of the label. Rows are capped at 5,000 as ppscore does. The dataset score is
the largest PPS over its features.

Run:  python scripts/phase65_pps_baseline.py [--workers 2]
Writes outputs/phase65/pps_baseline.json
"""
from __future__ import annotations

import argparse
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
OUT = ROOT / "outputs" / "phase65"
SEED = 42
THRESHOLD = 0.8            # the Deepchecks default condition


def pps(x: np.ndarray, y: np.ndarray, rng) -> float:
    from sklearn.metrics import f1_score
    from sklearn.model_selection import cross_val_score
    from sklearn.tree import DecisionTreeClassifier
    if np.nanstd(x) == 0:
        return 0.0
    x = np.nan_to_num(x, nan=np.nanmedian(x)).reshape(-1, 1)
    model = cross_val_score(DecisionTreeClassifier(random_state=SEED), x, y,
                            cv=4, scoring="f1_weighted").mean()
    vals, counts = np.unique(y, return_counts=True)
    naive = f1_score(y, np.full_like(y, vals[np.argmax(counts)]), average="weighted")
    shuffled = f1_score(y, rng.permutation(y), average="weighted")
    base = max(naive, shuffled)
    if base >= 1:
        return 0.0
    return float(max(0.0, (model - base) / (1 - base)))


def max_pps(X: pd.DataFrame, y: pd.Series) -> float:
    rng = np.random.default_rng(SEED)
    if len(X) > 5000:
        idx = rng.choice(len(X), 5000, replace=False)
        X, y = X.iloc[idx], y.iloc[idx]
    yv = pd.Categorical(y.astype(str)).codes
    return max(pps(X[c].to_numpy(dtype=float), yv, rng) for c in X.columns)


def one(name):
    from phase38_baselines_full import circular_label
    from phase64_anchor_variance import load
    t0 = time.time()
    try:
        X, y_pub = load(name)
    except Exception as exc:                                       # noqa: BLE001
        return {"dataset": name, "status": f"unloadable:{type(exc).__name__}"}
    X = X.reset_index(drop=True).apply(pd.to_numeric, errors="coerce")
    y_pub = pd.Series(y_pub).reset_index(drop=True)
    y_con, _ = circular_label(X)
    if y_con is None:
        return {"dataset": name, "status": "no-constructed-label"}
    return {"dataset": name, "status": "ok", "n": len(X), "p": X.shape[1],
            "pps_constructed": round(max_pps(X, pd.Series(y_con)), 4),
            "pps_published": round(max_pps(X, y_pub), 4),
            "seconds": round(time.time() - t0, 1)}


def auc_ci(c, h, rng, boot=2000):
    from sklearn.metrics import roc_auc_score
    c, h = np.asarray(c, float), np.asarray(h, float)
    y = np.r_[np.ones(len(c)), np.zeros(len(h))]
    pt = roc_auc_score(y, np.r_[c, h])
    bs = []
    for _ in range(boot):
        i = rng.integers(0, len(c), len(c))
        try:
            bs.append(roc_auc_score(y, np.r_[c[i], h[i]]))
        except ValueError:
            pass
    return round(float(pt), 4), [round(float(np.percentile(bs, 2.5)), 4),
                                 round(float(np.percentile(bs, 97.5)), 4)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    p38 = json.loads((ROOT / "outputs/phase38/baselines_full.json").read_text())
    all_names = [r["dataset"] for r in p38["rows"]]
    decidable = set(json.loads((ROOT / "outputs/phase59/baselines_all37.json")
                               .read_text())["decidable_datasets"])
    rows = []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(one, all_names):
            rows.append(r)
            print(f"  [{len(rows):>2}/{len(all_names)}] {r['dataset']:<22} {r['status']}"
                  f" {r.get('pps_constructed','')} {r.get('pps_published','')}", flush=True)
    ok = [r for r in rows if r["status"] == "ok"]
    dec = [r for r in ok if r["dataset"] in decidable]
    rng = np.random.default_rng(0)
    res = {}
    for tag, sub in (("all", ok), ("decidable", dec)):
        auc, ci = auc_ci([r["pps_constructed"] for r in sub],
                         [r["pps_published"] for r in sub], rng)
        res[tag] = {"n": len(sub), "separation_auc": auc, "ci95": ci,
                    "constructed_flagged_at_0.8": sum(r["pps_constructed"] > THRESHOLD for r in sub),
                    "published_flagged_at_0.8": sum(r["pps_published"] > THRESHOLD for r in sub)}
    print("\n" + json.dumps(res, indent=2))
    (OUT / "pps_baseline.json").write_text(json.dumps({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "threshold": THRESHOLD, "results": res, "rows": rows}, indent=2))
    print(f"wrote {(OUT / 'pps_baseline.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
