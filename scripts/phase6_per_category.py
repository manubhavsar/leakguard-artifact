#!/usr/bin/env python3
"""Phase 6: per-category prediction — the task the literature actually reports.

Weninger (2013), Tanveer et al. (2019) and Kerz et al. (2021) all do the same
thing: take ONE of the 14 TED rating categories, normalise it, split at the
median, and predict that single binary outcome. Then average across the 14.
Tanveer's headline AUC 0.83 is that average.

Our three-class composite is a different and harder task: it folds 13 categories
into one score and keeps an ambiguous middle class. Reporting only that number
made us look far behind the field when, on the comparable task, we are not.

This script runs the comparable task properly:
  * share-of-ratings normalisation, as in Tanveer et al. (their scaling drops
    mean correlation with total views from 0.56 to -0.03; we measured 0.545 to
    0.085 independently)
  * median split per category
  * speaker-disjoint folds, because 24.5% of the corpus is repeat speakers
  * ROC AUC per category, plus the mean across all 14

Feature sets are selectable so the contribution of each can be read off directly
rather than asserted.

Run:  python scripts/phase6_per_category.py [--sets text,emb,text_emb,all]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase6"

CATEGORIES = ["Fascinating", "Inspiring", "Jaw-dropping", "Funny", "Beautiful",
              "Courageous", "Ingenious", "Persuasive", "Informative",
              "Confusing", "Longwinded", "Unconvincing", "Obnoxious", "OK"]
SEEDS = [42, 43]
FOLDS = 5


def build(sets: list[str]):
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    frames, cols = {}, {}
    frames["base"] = d
    cols["text"] = [c for c in tf.columns if c != "talk_id"]
    m = d.merge(tf, on="talk_id")

    if any(s in sets for s in ("emb", "text_emb", "all")):
        p = PROC / "text_embeddings.csv"
        if p.exists():
            em = pd.read_csv(p)
            m = m.merge(em, on="talk_id")
            cols["emb"] = [c for c in em.columns if c != "talk_id"]
        else:
            print(f"  (no {p.name} yet — embedding sets skipped)")
    if "all" in sets:
        p = PROC / "acoustic_features.csv"
        if p.exists():
            ac = pd.read_csv(p)
            m = m.merge(ac, on="talk_id")
            cols["audio"] = [c for c in ac.columns if c != "talk_id"]
    return m, cols


def evaluate(X, y, groups, model="hgb"):
    aucs = []
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            clf = (HistGradientBoostingClassifier(random_state=seed)
                   if model == "hgb"
                   else LogisticRegression(max_iter=3000, random_state=seed))
            mdl = Pipeline([("imp", SimpleImputer(strategy="median")),
                            ("sc", StandardScaler()), ("clf", clf)])
            mdl.fit(X.iloc[tr], y[tr])
            p = mdl.predict_proba(X.iloc[te])[:, 1]
            aucs.append(roc_auc_score(y[te], p))
    return float(np.mean(aucs)), float(np.std(aucs))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="text,emb,text_emb,all")
    args = ap.parse_args()
    sets = args.sets.split(",")
    OUT.mkdir(parents=True, exist_ok=True)

    m, cols = build(sets)
    print(f"talks: {len(m)}")
    for k, v in cols.items():
        print(f"  {k:<6} {len(v)} features")

    total = m[CATEGORIES].sum(axis=1)
    groups = m.speaker
    combos = {}
    if "text" in sets and "text" in cols:
        combos["text_only"] = cols["text"]
    if "emb" in sets and "emb" in cols:
        combos["embeddings_only"] = cols["emb"]
    if "text_emb" in sets and "emb" in cols:
        combos["text_plus_embeddings"] = cols["text"] + cols["emb"]
    if "all" in sets and "audio" in cols and "emb" in cols:
        combos["text_emb_audio"] = cols["text"] + cols["emb"] + cols["audio"]

    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "n_talks": int(len(m)),
              "task": ("per-category binary: share-of-ratings, median split, "
                       "as in Tanveer et al. (2019) / Kerz et al. (2021)"),
              "protocol": f"speaker-disjoint, {FOLDS} folds x {len(SEEDS)} seeds",
              "n_features": {k: len(v) for k, v in combos.items()},
              "results": {}}

    for name, feats in combos.items():
        X = m[feats]
        per = {}
        print(f"\n=== {name} ({len(feats)} features) ===")
        for cat in CATEGORIES:
            share = m[cat] / total
            y = (share > share.median()).astype(int).to_numpy()
            mu, sd = evaluate(X, y, groups)
            per[cat] = {"auc": round(mu, 4), "std": round(sd, 4)}
            print(f"  {cat:<14} AUC {mu:.4f} +/- {sd:.4f}")
        mean_auc = float(np.mean([v["auc"] for v in per.values()]))
        report["results"][name] = {"per_category": per,
                                   "mean_auc": round(mean_auc, 4)}
        print(f"  {'MEAN':<14} AUC {mean_auc:.4f}   "
              f"(Tanveer et al. text+prosody: 0.83)")

    (OUT / "per_category.json").write_text(json.dumps(report, indent=2))
    rows = [{"feature_set": n, "category": c, "auc": v["auc"], "std": v["std"]}
            for n, r in report["results"].items()
            for c, v in r["per_category"].items()]
    pd.DataFrame(rows).to_csv(OUT / "per_category.csv", index=False)

    print("\n" + "=" * 58)
    print("MEAN AUC ACROSS 14 CATEGORIES")
    print("=" * 58)
    for n, r in report["results"].items():
        print(f"  {n:<24} {r['mean_auc']:.4f}")
    print("  reference: Tanveer et al. 2019, text + prosody = 0.83")
    print(f"\nwrote {(OUT/'per_category.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
