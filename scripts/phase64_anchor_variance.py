#!/usr/bin/env python3
"""Phase 64: how much the calibrated ratio moves when the anchors are redrawn.

A reviewer asked how many seeds and anchor draws the screen uses and how much R
varies across them. In the reported runs each entry used one cross-validation
seed (42) and one anchor draw (seed 7): three anchors of five randomly chosen
columns each. This reruns every one of the 37 decidable entries, for both its
published and its constructed label, under five independent draws of the
anchor columns and the cross-validation split together, and reports the spread
of R and how often the verdict changes. Wall time is recorded per call, which
answers the runtime question on real benchmarks.

Run:  python scripts/phase64_anchor_variance.py [--workers 5] [--draws 5]
Writes outputs/phase64/anchor_variance.json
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
from leakguard import LeakGuard                                    # noqa: E402

OUT = ROOT / "outputs" / "phase64"
# draw 0 is the configuration every reported number used
DRAWS = [(7, 42), (101, 1101), (202, 2202), (303, 3303), (404, 4404),
         (505, 5505), (606, 6606), (707, 7707)]


def load(name: str):
    from phase19_leakguard_external import datasets as base_sets
    from phase30_wide_audit import OPENML, load_openml
    from phase36_wide_audit_v2 import CANDIDATES, load as load36
    for nm, did in OPENML:
        if nm == name:
            return load_openml(nm, did)
    for nm, did in CANDIDATES:
        if nm == name:
            return load36(did)
    bs = base_sets()
    if name in bs:
        X, y, _ = bs[name]
        return X.reset_index(drop=True), pd.Series(y).reset_index(drop=True)
    raise KeyError(name)


def one(task):
    name, n_draws = task
    from phase38_baselines_full import circular_label
    try:
        X, y_pub = load(name)
    except Exception as exc:                                       # noqa: BLE001
        return {"dataset": name, "status": f"unloadable:{type(exc).__name__}"}
    X = X.reset_index(drop=True)
    y_pub = pd.Series(y_pub).reset_index(drop=True)
    y_con, _ = circular_label(X)
    y_con = pd.Series(y_con).reset_index(drop=True)
    out = {"dataset": name, "status": "ok", "n": int(len(X)), "p": int(X.shape[1]),
           "published": [], "constructed": []}
    for label, y in (("published", y_pub), ("constructed", y_con)):
        for a_seed, cv_seed in DRAWS[:n_draws]:
            t0 = time.time()
            lg = LeakGuard(X, y, seeds=(cv_seed,))
            lg.calibrated_spread(seed=a_seed)
            r = [x for x in lg.results if x.name == "calibrated_spread"][0]
            out[label].append({"anchor_seed": a_seed, "cv_seed": cv_seed,
                               "verdict": r.verdict,
                               "ratio": r.numbers.get("ratio"),
                               "anchor_spread": r.numbers.get("anchor_spread"),
                               "seconds": round(time.time() - t0, 1)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--draws", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    names = json.loads((ROOT / "outputs/phase70/suite_summary.json")
                       .read_text())["decidable"]
    print(f"{len(names)} decidable entries x 2 labels x {a.draws} draws", flush=True)

    # keep entries already run with the same draws; delete the output to redo all
    prev = OUT / "anchor_variance.json"
    rows = ([r for r in json.loads(prev.read_text())["rows"]
             if r["dataset"] in names and len(r.get("published", [])) == a.draws]
            if prev.exists() else [])
    done = {r["dataset"] for r in rows}
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(one, [(n, a.draws) for n in names if n not in done]):
            rows.append(r)
            print(f"  [{len(rows):>2}/{len(names)}] {r['dataset']:<22} {r['status']}",
                  flush=True)
            (OUT / "anchor_variance.json").write_text(json.dumps({"rows": rows}, indent=2))

    ok = [r for r in rows if r["status"] == "ok"]
    per = []
    for r in ok:
        for label in ("published", "constructed"):
            rs = [d["ratio"] for d in r[label] if d["ratio"] is not None]
            vs = [d["verdict"] for d in r[label]]
            per.append({"dataset": r["dataset"], "label": label,
                        "ratio_mean": float(np.mean(rs)) if rs else None,
                        "ratio_sd": float(np.std(rs, ddof=1)) if len(rs) > 1 else None,
                        "verdicts": vs, "verdict_changes": len(set(vs)) > 1,
                        "ever_fail": "fail" in vs,
                        "draw0_verdict": vs[0]})
    d = pd.DataFrame(per)
    secs = [x["seconds"] for r in ok for lab in ("published", "constructed") for x in r[lab]]
    summ = {}
    for label in ("published", "constructed"):
        g = d[d.label == label]
        summ[label] = {
            "entries": int(len(g)),
            "median_sd_of_R": round(float(g.ratio_sd.median()), 4),
            "max_sd_of_R": round(float(g.ratio_sd.max()), 4),
            "entries_whose_verdict_changes": int(g.verdict_changes.sum()),
            "entries_ever_fail": int(g.ever_fail.sum())}
    summ["runtime_seconds"] = {
        "median": round(float(np.median(secs)), 1),
        "p90": round(float(np.percentile(secs, 90)), 1),
        "max": round(float(np.max(secs)), 1)}
    print("\n" + json.dumps(summ, indent=2))
    (OUT / "anchor_variance.json").write_text(json.dumps({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "draws": DRAWS[:a.draws], "summary": summ, "per_entry": per,
        "rows": rows}, indent=2))
    print(f"wrote {(OUT / 'anchor_variance.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
