#!/usr/bin/env python3
"""Phase 69: the whole 71-entry suite under one version of the screen.

Phases 30 and 36 scored the suite before the anchor became the median of a
three-label panel, so 55 of the 71 entries carried a verdict calibrated against
a single unit-weight anchor. Phase 59 rescored 16. This scores all 71, both
labels, with the released code and the reported seeds, including every entry
previously returned as inconclusive.

Decidability depends on X and the anchors alone, so the constructed label is
screened first and the published label only if the anchors have resolution.

Run:  python scripts/phase69_rescore_suite.py [--workers 10]
Writes outputs/phase69/suite.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import warnings
from multiprocessing import Pool

import pandas as pd

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "outputs" / "phase69"
SEED = 42


def screen(X, y):
    from leakguard import LeakGuard
    lg = LeakGuard(X, y, seeds=(SEED,))
    lg.calibrated_spread()
    r = [x for x in lg.results if x.name == "calibrated_spread"][0]
    return {"verdict": r.verdict, **r.numbers}


def one(name):
    from phase38_baselines_full import circular_label
    from phase64_anchor_variance import load
    t0 = time.time()
    try:
        X, y = load(name)
        X, y = X.reset_index(drop=True), pd.Series(y).reset_index(drop=True)
        out = {"dataset": name, "n": int(len(X)), "p": int(X.shape[1]),
               "classes": int(y.nunique()),
               "base_rate": round(float(y.value_counts(normalize=True).max()), 4)}
        yc, _ = circular_label(X)
        if yc is None:
            return {**out, "status": "label-not-constructible"}
        out["constructed"] = screen(X, pd.Series(yc).reset_index(drop=True))
        v = out["constructed"]["verdict"]
        out["published"] = ({"verdict": v} if v in ("inconclusive", "skipped")
                            else screen(X, y))
        return {**out, "status": "ok", "seconds": round(time.time() - t0, 1)}
    except Exception as exc:                                       # noqa: BLE001
        return {"dataset": name, "status": f"error:{type(exc).__name__}:{exc}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    old = []
    for f in ("phase30/wide_audit.json", "phase36/wide_audit_v2.json"):
        old += json.loads((ROOT / "outputs" / f).read_text())["rows"]
    names = [r["dataset"] for r in sorted(old, key=lambda r: -r["n"] * r["p"])]
    rows = []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(one, names, chunksize=1):
            rows.append(r)
            print(f"  [{len(rows):>2}/{len(names)}] {r['dataset']:<22} {r['status'][:60]:<10}"
                  f" con={r.get('constructed', {}).get('verdict')}"
                  f" pub={r.get('published', {}).get('verdict')}"
                  f" D={r.get('constructed', {}).get('anchor_spread')}", flush=True)
            (OUT / "suite.json").write_text(json.dumps({"seed": SEED, "rows": rows}, indent=2))
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
