#!/usr/bin/env python3
"""Phase 33: what is the reaction-marker channel worth under prior formulations?

The published work in this area cannot be re-run. Tanveer et al.'s data drop is
gone, its audio corpus has been withdrawn, and the forced-alignment step cannot
be reproduced. So this script does NOT claim to reproduce anyone's result, and
it does not assert that any published number is inflated.

What it can do is quantify the exposure. Weninger (2013), Tanveer et al. (2019)
and Kerz et al. (2021) all evaluate the same task -- take one of the 14 TED
rating categories, normalise, split at the median, predict it, average across
categories -- and all three take their text from TED transcripts. Those
transcripts contain the audience's response written into the input as
"(Laughter)" and "(Applause)". None of the three papers states whether these
were removed.

So: run THEIR task, on those same public transcripts, with and without the
markers. The difference is what the channel is worth under the protocol the
field reports. If a pipeline stripped the markers, the number is zero for them
and the exercise costs nothing. If it did not, this is the size of the effect
sitting inside the published figure.

That conditional is the honest claim, and it is the one this script supports:
an exposure, measured, not an accusation.

Protocol is stricter than the papers': speaker-disjoint folds, repeated CV.

Run:  python scripts/phase33_priorwork_marker_channel.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase33"

CATEGORIES = ["Fascinating", "Inspiring", "Jaw-dropping", "Funny", "Beautiful",
              "Courageous", "Ingenious", "Persuasive", "Informative",
              "Confusing", "Longwinded", "Unconvincing", "Obnoxious", "OK"]
SEEDS = [42, 43]
FOLDS = 5


def evaluate(X, y, groups):
    """Returns per-fold AUC and UAR. UAR is Weninger's metric, AUC is Tanveer's."""
    aucs, uars = [], []
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            mdl = Pipeline([("imp", SimpleImputer(strategy="median")),
                            ("sc", StandardScaler()),
                            ("clf", HistGradientBoostingClassifier(random_state=seed))])
            mdl.fit(X.iloc[tr], y[tr])
            p = mdl.predict_proba(X.iloc[te])[:, 1]
            aucs.append(roc_auc_score(y[te], p))
            uars.append(balanced_accuracy_score(y[te], (p > 0.5).astype(int)))
    return np.array(aucs), np.array(uars)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    lf = pd.read_csv(PROC / "text_leakage_features.csv")

    m = d.merge(tf, on="talk_id").merge(lf, on="talk_id")
    honest = [c for c in tf.columns if c != "talk_id"]
    markers = [c for c in lf.columns if c != "talk_id"]
    print(f"talks: {len(m)}   honest text features: {len(honest)}   "
          f"reaction-marker features: {len(markers)}")

    total = m[CATEGORIES].sum(axis=1)
    groups = m.speaker
    rows = []

    print(f"\n{'category':<15}{'AUC honest':>12}{'AUC +markers':>14}{'dAUC':>9}"
          f"{'UAR honest':>12}{'UAR +markers':>14}{'dUAR':>9}{'p':>10}")
    print("-" * 95)

    for cat in CATEGORIES:
        share = m[cat] / total
        y = (share > share.median()).astype(int).to_numpy()
        a_h, u_h = evaluate(m[honest], y, groups)
        a_m, u_m = evaluate(m[honest + markers], y, groups)
        # paired across identical folds
        t, p = stats.ttest_rel(a_m, a_h)
        rows.append({"category": cat,
                     "auc_honest": round(float(a_h.mean()), 4),
                     "auc_with_markers": round(float(a_m.mean()), 4),
                     "delta_auc": round(float(a_m.mean() - a_h.mean()), 4),
                     "uar_honest": round(float(u_h.mean()), 4),
                     "uar_with_markers": round(float(u_m.mean()), 4),
                     "delta_uar": round(float(u_m.mean() - u_h.mean()), 4),
                     "p_paired": round(float(p), 5)})
        r = rows[-1]
        print(f"{cat:<15}{r['auc_honest']:>12.4f}{r['auc_with_markers']:>14.4f}"
              f"{r['delta_auc']:>+9.4f}{r['uar_honest']:>12.4f}"
              f"{r['uar_with_markers']:>14.4f}{r['delta_uar']:>+9.4f}"
              f"{r['p_paired']:>10.4f}", flush=True)

    mean_auc_h = float(np.mean([r["auc_honest"] for r in rows]))
    mean_auc_m = float(np.mean([r["auc_with_markers"] for r in rows]))
    mean_uar_h = float(np.mean([r["uar_honest"] for r in rows]))
    mean_uar_m = float(np.mean([r["uar_with_markers"] for r in rows]))
    n_sig = sum(1 for r in rows if r["p_paired"] < 0.05 and r["delta_auc"] > 0)

    print("\n" + "=" * 95)
    print(f"  mean AUC   honest {mean_auc_h:.4f}  with markers {mean_auc_m:.4f}"
          f"   delta {mean_auc_m - mean_auc_h:+.4f}")
    print(f"  mean UAR   honest {mean_uar_h:.4f}  with markers {mean_uar_m:.4f}"
          f"   delta {mean_uar_m - mean_uar_h:+.4f}")
    print(f"  categories where markers help at p<0.05: {n_sig}/{len(rows)}")
    print(f"\n  reference points (NOT reproductions):")
    print(f"    Tanveer et al. 2019b  mean AUC 0.83 (text+prosody)")
    print(f"    Weninger et al. 2013  UAR 74.9% positive / 60.3% other tags")
    print(f"    Kerz et al. 2021      69% mean accuracy")

    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "n_talks": int(len(m)),
               "task": "per-category share-of-ratings, median split, as reported "
                       "by Weninger 2013 / Tanveer 2019 / Kerz 2021",
               "protocol": f"speaker-disjoint, {FOLDS} folds x {len(SEEDS)} seeds",
               "claim": "This measures the exposure of the published FORMULATION "
                        "to reaction markers on the same public transcripts. It "
                        "is not a reproduction of any published pipeline, and "
                        "asserts nothing about whether any specific paper "
                        "retained the markers -- none of them states it.",
               "mean_auc_honest": round(mean_auc_h, 4),
               "mean_auc_with_markers": round(mean_auc_m, 4),
               "delta_auc": round(mean_auc_m - mean_auc_h, 4),
               "mean_uar_honest": round(mean_uar_h, 4),
               "mean_uar_with_markers": round(mean_uar_m, 4),
               "delta_uar": round(mean_uar_m - mean_uar_h, 4),
               "n_categories_significant": n_sig,
               "rows": rows}
    (OUT / "priorwork_marker_channel.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {(OUT / 'priorwork_marker_channel.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
