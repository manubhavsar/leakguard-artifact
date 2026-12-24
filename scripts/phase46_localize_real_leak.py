#!/usr/bin/env python3
"""Phase 46: localise a REAL leak, not a planted one.

Every localisation result so far is measured against a planted set, because
precision and recall need ground truth and planting is the only way to get it.
That leaves a fair objection open: the localiser has never been asked to find a
leak that occurred naturally.

This project has exactly one such case, and knows the answer independently.
The withdrawn v1 label was a z-scored sum of five named features, recorded in
its README before any of this analysis existed -- so the ground truth comes
from provenance, not from construction. The localiser sees X and y and is told
neither k nor which columns were used.

Run:  python scripts/phase46_localize_real_leak.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard                                    # noqa: E402

SEED = 7
V1_INGREDIENTS = ["lex_ttr", "read_flesch_ease", "sent_swing_mean_abs",
                  "pace_words_per_sec", "rhet_question_per100sent"]
OUT = ROOT / "outputs" / "phase46"


def main() -> int:
    PROC = ROOT / "data" / "processed"
    ds = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    df = (ds[["talk_id", "engagement_label"]].merge(tf, on="talk_id"))
    feat = [c for c in tf.columns if c != "talk_id"]
    df = df.dropna(subset=feat).reset_index(drop=True)

    X = df[feat].replace([np.inf, -np.inf], np.nan)
    X = X.loc[:, X.notna().mean() > 0.98].fillna(X.median(numeric_only=True))
    missing = [c for c in V1_INGREDIENTS if c not in X.columns]
    if missing:
        print(f"FATAL: v1 ingredients absent from the feature matrix: {missing}")
        return 1

    # rebuild the v1 circular label exactly as phase 3 does
    z = (df[V1_INGREDIENTS] - df[V1_INGREDIENTS].mean()) / df[V1_INGREDIENTS].std()
    circ = z.sum(axis=1)
    lo, hi = np.quantile(circ, [1 / 3, 2 / 3])
    y = pd.cut(circ, [-np.inf, lo, hi, np.inf], labels=[0, 1, 2]).astype(int)

    print(f"  X: {X.shape[0]} talks x {X.shape[1]} features "
          f"(the 5 v1 ingredients are among them)")
    print(f"  y: the v1 circular label, ground truth = {V1_INGREDIENTS}\n")

    lg = LeakGuard(X, pd.Series(y).reset_index(drop=True), seeds=(SEED,))
    lg.calibrated_spread()
    verdict = [r for r in lg.results if r.name == "calibrated_spread"][0]
    print(f"  screen verdict : {verdict.verdict.upper()}  "
          f"(ratio {verdict.numbers.get('ratio')})")

    lg.localize_leak()
    loc = [r for r in lg.results if r.name == "localize_leak"][0]
    suspects = loc.numbers["suspects"]
    ranking = loc.numbers["ranking"]
    planted = set(V1_INGREDIENTS)
    hit = [c for c in suspects if c in planted]
    recall = len(hit) / len(planted)
    precision = len(hit) / len(suspects) if suspects else 0.0

    print(f"\n  localiser chose {len(suspects)} of {X.shape[1]} columns, "
          f"never told k:")
    for c in suspects:
        print(f"    {'HIT ' if c in planted else 'miss'}  {c}")
    print(f"\n  recall    {recall:.3f}  ({len(hit)}/{len(planted)} v1 ingredients found)")
    print(f"  precision {precision:.3f}")
    missed = sorted(planted - set(suspects))
    if missed:
        print(f"  not recovered: {missed}")

    print("\n  full ranking by standardised linear weight (top 12):")
    for i, r in enumerate(ranking[:12], 1):
        mark = "  <== v1 ingredient" if r["feature"] in planted else ""
        print(f"    {i:>2}. {r['feature']:<30} {r['importance']:.4f}{mark}")
    ranks = {r["feature"]: i for i, r in enumerate(ranking, 1)}
    print("\n  where each v1 ingredient ranked out of 70 features:")
    for c in V1_INGREDIENTS:
        print(f"    {c:<30} rank {ranks.get(c, '>25')}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "localize_real_leak.json").write_text(json.dumps({
        "note": ("ground truth from the withdrawn prototype's own README, not "
                 "from planting; the localiser was told neither k nor the set"),
        "n": int(X.shape[0]), "p": int(X.shape[1]),
        "planted": V1_INGREDIENTS, "suspects": suspects,
        "recall": round(recall, 4), "precision": round(precision, 4),
        "k_chosen": loc.numbers["k"], "ranking_top25": ranking,
        "verdict": verdict.verdict, "ratio": verdict.numbers.get("ratio"),
    }, indent=2))
    print(f"\n  wrote {(OUT / 'localize_real_leak.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
