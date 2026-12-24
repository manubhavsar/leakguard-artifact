#!/usr/bin/env python3
"""Phase 57: every documented feature-derived target in the suite, not just one.

Phase 48 took the one benchmark whose documentation says outright that the
label is computed from a feature column -- ELEC2 -- and ran the screen on it.
That answered the reviewer's objection about planted leaks with a single case,
which is better than none and thinner than it should be.

The provenance audit of phase 47 classified three benchmarks as having labels
that are functions of their own feature columns:

  electricity  (151)  D  a threshold on nswprice against its trailing mean
  climate     (1467)  T  the outcome of a deterministic simulator run on the
                         feature columns, which are that simulator's inputs
  hill-valley (1479)  T  a shape property of the 100 ordinate columns

None of the three was constructed by us, and none was chosen after seeing a
verdict: the class assignment was written down in phase 47 from the registry's
own documentation before any of these runs. This script puts all three through
the same four steps phase 48 applied to ELEC2 -- default screen, composite,
diagnosis, localiser -- so the real-world evidence is three cases with their
results reported whichever way they fall.

Run:  python scripts/phase57_real_targets.py
Writes outputs/phase57/real_targets.json
"""
from __future__ import annotations

import json
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard                                    # noqa: E402

OUT = ROOT / "outputs" / "phase57"
SEED = 42
MAX_N = 2500

CASES = [
    {"name": "climate", "data_id": 1467, "provenance_class": "T",
     "documented": "simulation crashes from the simulator's own input "
                   "parameters, which are the feature columns"},
    {"name": "hill-valley", "data_id": 1479, "provenance_class": "T",
     "documented": "hill or valley, a shape property of the 100 ordinate "
                   "columns"},
]


def load(did: int):
    d = fetch_openml(data_id=did, as_frame=True, parser="auto")
    X = d.data.select_dtypes(include=[np.number]).copy()
    y = pd.Series(d.target).astype(str)
    keep = X.notna().all(axis=1) & y.notna()
    X, y = X[keep], y[keep]
    X = X.loc[:, X.std() > 0]
    rng = np.random.default_rng(SEED)
    if len(X) > MAX_N:
        idx = rng.choice(len(X), MAX_N, replace=False)
        X, y = X.iloc[idx], y.iloc[idx]
    return X.reset_index(drop=True), y.reset_index(drop=True)


def screen(X, y):
    lg = LeakGuard(X, y, seeds=(SEED,))
    lg.model_family_spread()
    lg.calibrated_spread()
    v = {r.name: r for r in lg.results}
    cal = v["calibrated_spread"]
    return {"raw_verdict": v["model_family_spread"].verdict,
            "raw_spread": v["model_family_spread"].numbers.get("spread"),
            "calibrated_verdict": cal.verdict,
            "ratio": cal.numbers.get("ratio"),
            "anchor_spread": cal.numbers.get("anchor_spread")}


def composite(X, y):
    lg = LeakGuard(X, y, seeds=(SEED,))
    lg.composite_screen()
    r = {x.name: x for x in lg.results}.get("composite_screen")
    if r is None:
        return {"available": False}
    nums = r.numbers or {}
    return {"available": True, "verdict": r.verdict,
            "components": nums.get("components"),
            "strongest": nums.get("strongest"),
            "score": nums.get("score")}


def diagnose(X, y):
    lin = float(cross_val_score(LogisticRegression(max_iter=2000),
                                X, y, cv=5).mean())
    flex = float(cross_val_score(
        RandomForestClassifier(n_estimators=200, random_state=0),
        X, y, cv=5).mean())
    stumps = {c: round(float(cross_val_score(
        DecisionTreeClassifier(max_depth=1, random_state=0),
        X[[c]], y, cv=5).mean()), 4) for c in X.columns}
    top = max(stumps, key=stumps.get)
    return {"base_rate": round(float(pd.Series(y)
                                     .value_counts(normalize=True).max()), 4),
            "best_linear_all_features": round(lin, 4),
            "best_flexible_all_features": round(flex, 4),
            "spread_linear_minus_flexible": round(lin - flex, 4),
            "best_single_feature": top,
            "best_single_feature_accuracy": stumps[top],
            "stump_beats_linear_on_all_features": stumps[top] > lin}


def localise(X, y):
    lg = LeakGuard(X, y, seeds=(SEED,))
    lg.localize_leak()
    r = {x.name: x for x in lg.results}.get("localize_leak")
    if r is None:
        return {"available": False}
    nums = r.numbers or {}
    s = nums.get("suspects")
    return {"available": True, "verdict": r.verdict,
            "suspects": list(s)[:10] if s else s,
            "n_suspects": len(s) if s else 0,
            "k_chosen": nums.get("k_chosen")}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in CASES:
        print(f"\n=== {case['name']} (OpenML {case['data_id']}) ===")
        print(f"    documented label: {case['documented']}")
        X, y = load(case["data_id"])
        print(f"    n={len(X)} p={X.shape[1]} classes={y.nunique()}")
        sc = screen(X, y)
        print(f"    default screen : {sc['calibrated_verdict']} "
              f"(ratio {sc['ratio']})")
        co = composite(X, y)
        print(f"    composite      : {co.get('verdict')} "
              f"(strongest {co.get('strongest')} {co.get('score')})")
        dg = diagnose(X, y)
        print(f"    linear {dg['best_linear_all_features']} vs flexible "
              f"{dg['best_flexible_all_features']}; best stump "
              f"{dg['best_single_feature']} {dg['best_single_feature_accuracy']}")
        lo = localise(X, y)
        print(f"    localiser      : {lo.get('verdict')}, "
              f"{lo.get('n_suspects')} suspects {lo.get('suspects')}")
        rows.append({**case, "n": len(X), "p": int(X.shape[1]),
                     "n_classes": int(y.nunique()), "screen": sc,
                     "composite": co, "diagnosis": dg, "localiser": lo})

    out = {"cases": rows,
           "note": "The three benchmarks whose OpenML documentation describes a "
                   "label computed from the feature columns are electricity "
                   "(phase 48), climate and hill-valley (here). The provenance "
                   "classes were assigned in phase 47 from the documentation "
                   "alone, before any of these screens was run."}
    (OUT / "real_targets.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {(OUT / 'real_targets.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
