#!/usr/bin/env python3
"""Phase 59: the baseline comparison on every decidable entry, not 21 of them.

Phase 49 scored ten screens on 21 entries and a reviewer asked the obvious
question: the primary evaluation has 37 decidable entries, so why were 16
excluded? The answer is storage rather than data. The nine baselines were
computed for all 71 benchmarks in phase 38, but the shipped statistic's
per-entry calibrated ratio was only written out by phase 36, which covers the
45-dataset tranche. Phase 30's 26 earlier entries recorded verdicts and raw
spreads and not the ratio itself, so the join dropped them.

Nothing about the missingness depends on a dataset's characteristics or on how
it scored; it depends on which run wrote which field. This recomputes the
missing ratios with the same frozen detector and redoes the comparison on every
decidable entry, so the question does not need an explanation any more.

Run:  python scripts/phase59_baselines_all37.py [--workers 6]
Writes outputs/phase59/baselines_all37.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard                                    # noqa: E402

OUT = ROOT / "outputs" / "phase59"
SEED = 42
BOOT = 2000

PRETTY = {
    "max_abs_corr": "strongest single-feature Spearman",
    "max_mutual_info": "strongest single-feature mutual information",
    "best_single_auc": "best single-feature AUC",
    "best_stump": "best single-feature decision stump",
    "linear_accuracy": "linear accuracy (`too good to be true')",
    "linear_minus_forest": "linear minus random forest",
    "linear_minus_boosting": "linear minus gradient boosting",
    "importance_concentration": "random-forest importance concentration",
    "family_spread": "model-family spread S",
    "calibrated_ratio": "calibrated ratio R (shipped)",
}
OURS = {"family_spread", "calibrated_ratio",
        "linear_minus_forest", "linear_minus_boosting"}


def _ratio(X, y):
    lg = LeakGuard(X, pd.Series(y).reset_index(drop=True), seeds=(SEED,))
    lg.calibrated_spread()
    r = [x for x in lg.results if x.name == "calibrated_spread"][0]
    return r.verdict, r.numbers.get("ratio"), r.numbers.get("anchor_spread")


def one(name: str) -> dict:
    """Recompute the shipped statistic for one phase-30 entry."""
    from phase30_wide_audit import OPENML, load_openml
    from phase19_leakguard_external import datasets as base_sets
    from phase38_baselines_full import circular_label

    t0 = time.time()
    X = y = None
    for nm, did in OPENML:
        if nm == name:
            X, y = load_openml(nm, did)
            break
    if X is None:
        bs = base_sets()
        if name in bs:
            Xb, yb, _ = bs[name]
            X = Xb.reset_index(drop=True)
            y = pd.Series(yb).reset_index(drop=True)
    if X is None:
        return {"dataset": name, "status": "not-loadable"}

    y_c, _planted = circular_label(X)
    if y_c is None:
        return {"dataset": name, "status": "anchor-not-constructible"}
    try:
        vc, rc, anc = _ratio(X, y_c.reset_index(drop=True))
        vh, rh, _ = _ratio(X, y)
    except Exception as exc:                                       # noqa: BLE001
        return {"dataset": name, "status": f"error:{type(exc).__name__}"}
    return {"dataset": name, "status": "ok", "ratio_circ": rc,
            "ratio_honest": rh, "anchor_spread": anc,
            "cal_circ": vc, "cal_honest": vh,
            "inconclusive": bool("inconclusive" in (vc, vh)),
            "seconds": round(time.time() - t0, 1)}


def auc_ci(circ, honest, rng):
    c, h = np.asarray(circ, float), np.asarray(honest, float)
    n = len(c)
    y = np.r_[np.ones(n), np.zeros(n)]
    point = roc_auc_score(y, np.r_[c, h])
    boot = []
    for _ in range(BOOT):
        i = rng.integers(0, n, n)
        try:
            boot.append(roc_auc_score(y, np.r_[c[i], h[i]]))
        except ValueError:
            pass
    return (round(float(point), 4),
            [round(float(np.percentile(boot, 2.5)), 4),
             round(float(np.percentile(boot, 97.5)), 4)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    p30 = json.loads((ROOT / "outputs/phase30/wide_audit.json").read_text())["rows"]
    p36 = json.loads((ROOT / "outputs/phase36/wide_audit_v2.json").read_text())["rows"]
    p38 = json.loads((ROOT / "outputs/phase38/baselines_full.json").read_text())["rows"]
    base = {r["dataset"]: r for r in p38}

    have = {r["dataset"]: (r["ratio_circ"], r["ratio_honest"])
            for r in p36 if r.get("ratio_circ") is not None}
    # phase 30 entries that were decidable and are missing a stored ratio
    need = [r["dataset"] for r in p30
            if not r["inconclusive"] and r["spread_honest"] != "skipped"
            and r["dataset"] not in have and r["dataset"] in base]
    print(f"stored ratios: {len(have)}   to recompute: {len(need)}")
    for n in need:
        print(f"   {n}")

    recomputed = []
    if need:
        with Pool(args.workers) as pool:
            for row in pool.imap_unordered(one, need):
                recomputed.append(row)
                print(f"  {row['dataset']:<22}{row.get('status')}"
                      f"  circ={row.get('ratio_circ')} "
                      f"honest={row.get('ratio_honest')}", flush=True)

    for r in recomputed:
        if r.get("status") == "ok" and not r["inconclusive"]:
            have[r["dataset"]] = (r["ratio_circ"], r["ratio_honest"])

    decidable = sorted(d for d, (c, h) in have.items()
                       if c is not None and h is not None and d in base)
    print(f"\ncomparison now runs on {len(decidable)} decidable entries")

    rng = np.random.default_rng(0)
    stats = list(base[decidable[0]]["circular"].keys())
    rows = []
    for st in stats:
        pt, ci = auc_ci([base[d]["circular"][st] for d in decidable],
                        [base[d]["honest"][st] for d in decidable], rng)
        rows.append({"statistic": st, "label": PRETTY.get(st, st),
                     "ours": st in OURS, "separation_auc": pt, "ci95": ci})
    pt, ci = auc_ci([have[d][0] for d in decidable],
                    [have[d][1] for d in decidable], rng)
    rows.append({"statistic": "calibrated_ratio",
                 "label": PRETTY["calibrated_ratio"], "ours": True,
                 "separation_auc": pt, "ci95": ci})
    rows.sort(key=lambda r: -r["separation_auc"])

    prev = json.loads(
        (ROOT / "outputs/phase49/baseline_comparison.json").read_text())
    prev_rank = [r["statistic"] for r in prev["on_decidable"]]
    now_rank = [r["statistic"] for r in rows]

    print(f"\n{'auc':>7}  {'ci95':<20} statistic")
    for r in rows:
        print(f"{r['separation_auc']:>7.3f}  {str(r['ci95']):<20}"
              f"{'* ' if r['ours'] else '  '}{r['label']}")
    print(f"\nranking unchanged from the 21-entry comparison: "
          f"{prev_rank == now_rank}")
    if prev_rank != now_rank:
        print(f"  was: {prev_rank}")
        print(f"  now: {now_rank}")

    (OUT / "baselines_all37.json").write_text(json.dumps({
        "n_decidable": len(decidable), "decidable_datasets": decidable,
        "recomputed_entries": recomputed,
        "note": "Every decidable entry in the 71-benchmark suite. The 16 "
                "entries phase 49 could not use were missing a stored "
                "per-entry calibrated ratio, not missing data: phase 30 "
                "recorded verdicts and raw spreads only. They are recomputed "
                "here with the same frozen detector.",
        "on_decidable": rows,
        "ranking_matches_21_entry_comparison": prev_rank == now_rank,
        "previous_ranking": prev_rank,
        "bootstrap_draws": BOOT, "seed": 0}, indent=2))
    print(f"\nwrote {(OUT / 'baselines_all37.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
