#!/usr/bin/env python3
"""Phase 14: pricing the audio-segmentation leakage channel.

docs/AUDIT.md found that between-segment gap time correlates with removed
laughter/applause (rho=0.496 / 0.367) and concluded such features should never
be constructed. That conclusion was never priced the way conditions B and C in
phase3_leakage_audit.py priced the text-side channels -- the paper says
"Audio segmentation gaps buy an unknown amount." This script closes that gap:
build the four gap-timing features AUDIT.md identified, add them to the honest
174-feature acoustic set, and measure the counterfactual accuracy/QWK gain
under the same speaker-disjoint, repeated-CV protocol as everywhere else in
the paper.

Run:  python scripts/phase12_gap_leakage_price.py
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              RandomForestClassifier, VotingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             mean_absolute_error)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from scipy.stats import ttest_rel

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
ACO = ROOT / "data" / "acoustic"
OUT = ROOT / "outputs" / "phase14"

SEEDS = [42, 43, 44, 45]
FOLDS = 5
ORDER = ["Low", "Medium", "High"]
ORD = {k: i for i, k in enumerate(ORDER)}
SEG_RE = re.compile(r"^(.*)-([\d.]+)-([\d.]+)-<")


def build_gap_features() -> pd.DataFrame:
    """Total gap time, count of gaps>1s, mean gap, non-speech fraction --
    the four features AUDIT.md measured correlating with laughter/applause."""
    seg = pd.read_parquet(ACO / "tedlium_segment_features.parquet")
    seg = seg[seg["talk_id"] != "inter_segment_gap"]
    if "error" in seg:
        seg = seg[seg["error"].isna()]

    parsed = seg["segment_id"].str.extract(SEG_RE)
    seg = seg.assign(_start=pd.to_numeric(parsed[1], errors="coerce"),
                     _end=pd.to_numeric(parsed[2], errors="coerce"))
    seg = seg.dropna(subset=["_start", "_end"]).sort_values(["talk_id", "_start"])

    rows = []
    for tid, g in seg.groupby("talk_id"):
        starts = g["_start"].to_numpy()
        ends = g["_end"].to_numpy()
        speech_sec = float(g["duration_sec"].sum())
        if len(g) < 2:
            rows.append({"talk_id": tid, "gap_total_sec": 0.0,
                        "gap_n_over1s": 0, "gap_mean_sec": 0.0,
                        "gap_nonspeech_frac": 0.0})
            continue
        gaps = np.maximum(0.0, starts[1:] - ends[:-1])
        total = float(gaps.sum())
        rows.append({
            "talk_id": tid,
            "gap_total_sec": total,
            "gap_n_over1s": int((gaps > 1.0).sum()),
            "gap_mean_sec": float(gaps.mean()),
            "gap_nonspeech_frac": total / (total + speech_sec) if (total + speech_sec) > 0 else 0.0,
        })
    return pd.DataFrame(rows)


def pipe(clf):
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()), ("clf", clf)])


def models(seed: int) -> dict:
    base = {
        "logistic_regression": pipe(LogisticRegression(max_iter=3000, random_state=seed)),
        "svm_rbf": pipe(SVC(random_state=seed)),
        "random_forest": pipe(RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=-1)),
        "hist_gradient_boosting": pipe(HistGradientBoostingClassifier(random_state=seed)),
        "mlp": pipe(MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600, random_state=seed)),
    }
    base["ensemble_soft_vote"] = Pipeline([
        ("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
        ("clf", VotingClassifier(estimators=[
            ("lr", LogisticRegression(max_iter=3000, random_state=seed)),
            ("rf", RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=-1)),
            ("hgb", HistGradientBoostingClassifier(random_state=seed)),
            ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600, random_state=seed)),
        ], voting="soft", n_jobs=1))])
    return base


def evaluate(X, y, groups, tag):
    yo = y.map(ORD).to_numpy()
    res = {}
    print(f"\n=== {tag} ===  n={len(X)}  features={X.shape[1]}")
    for name in models(SEEDS[0]):
        acc, f1, qwk, mae = [], [], [], []
        for seed in SEEDS:
            cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
            mdl = models(seed)[name]
            for tr, te in cv.split(X, y, groups):
                mdl.fit(X.iloc[tr], y.iloc[tr])
                pred = mdl.predict(X.iloc[te])
                po = pd.Series(pred).map(ORD).to_numpy()
                acc.append(accuracy_score(y.iloc[te], pred))
                f1.append(f1_score(y.iloc[te], pred, average="macro"))
                qwk.append(cohen_kappa_score(yo[te], po, weights="quadratic"))
                mae.append(mean_absolute_error(yo[te], po))
        res[name] = {
            "accuracy": {"mean": round(float(np.mean(acc)), 4),
                         "std": round(float(np.std(acc)), 4),
                         "ci95": [round(float(np.percentile(acc, 2.5)), 4),
                                  round(float(np.percentile(acc, 97.5)), 4)],
                         "values": [round(float(v), 4) for v in acc]},
            "f1_macro": {"mean": round(float(np.mean(f1)), 4), "std": round(float(np.std(f1)), 4)},
            "qwk": {"mean": round(float(np.mean(qwk)), 4), "std": round(float(np.std(qwk)), 4),
                    "values": [round(float(v), 4) for v in qwk]},
            "mae": {"mean": round(float(np.mean(mae)), 4), "std": round(float(np.std(mae)), 4)},
        }
        r = res[name]
        print(f"  {name:<24} acc {r['accuracy']['mean']:.4f}+/-{r['accuracy']['std']:.4f}"
              f"  QWK {r['qwk']['mean']:+.4f}  MAE {r['mae']['mean']:.4f}")
    return res


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    gap = build_gap_features()
    print(f"gap features built for {len(gap)} talks")

    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    af = pd.read_csv(PROC / "acoustic_features.csv")
    acols = [c for c in af.columns if c != "talk_id"]

    base = d[["talk_id", "speaker", "tedlium_talk_id", "engagement_label"]].dropna(
        subset=["tedlium_talk_id", "engagement_label"])
    m = base.merge(af, on="talk_id").merge(
        gap, left_on="tedlium_talk_id", right_on="talk_id", suffixes=("", "_gap"))
    m = m.dropna(subset=acols).reset_index(drop=True)
    print(f"talks with honest acoustic features + gap features: {len(m)}")

    y, g = m["engagement_label"], m["speaker"]
    gcols = ["gap_total_sec", "gap_n_over1s", "gap_mean_sec", "gap_nonspeech_frac"]

    rep = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_talks": int(len(m)),
        "protocol": {"cv": f"speaker-disjoint StratifiedGroupKFold, {FOLDS} folds x {len(SEEDS)} seeds",
                    "estimates_per_model": FOLDS * len(SEEDS)},
        "gap_features": gcols,
        "n_acoustic_honest": len(acols),
    }

    rep["audio_honest"] = evaluate(m[acols], y, g, "AUDIO HONEST (no gap-timing)")
    rep["audio_plus_gap_leakage"] = evaluate(m[acols + gcols], y, g,
                                              "AUDIO + GAP-TIMING LEAKAGE")

    h = np.array(rep["audio_honest"]["ensemble_soft_vote"]["accuracy"]["values"])
    l = np.array(rep["audio_plus_gap_leakage"]["ensemble_soft_vote"]["accuracy"]["values"])
    hq = np.array(rep["audio_honest"]["ensemble_soft_vote"]["qwk"]["values"])
    lq = np.array(rep["audio_plus_gap_leakage"]["ensemble_soft_vote"]["qwk"]["values"])
    t_acc, p_acc = ttest_rel(l, h)
    t_qwk, p_qwk = ttest_rel(lq, hq)
    rep["headline"] = {
        "honest_accuracy": round(float(h.mean()), 4),
        "with_gap_leakage_accuracy": round(float(l.mean()), 4),
        "inflation_pp": round(float((l.mean() - h.mean()) * 100), 2),
        "honest_qwk": round(float(hq.mean()), 4),
        "with_gap_leakage_qwk": round(float(lq.mean()), 4),
        "inflation_qwk": round(float(lq.mean() - hq.mean()), 4),
        "accuracy_ttest": {"t": round(float(t_acc), 3), "p": round(float(p_acc), 5),
                           "significant_at_0.05": bool(p_acc < 0.05)},
        "qwk_ttest": {"t": round(float(t_qwk), 3), "p": round(float(p_qwk), 5),
                     "significant_at_0.05": bool(p_qwk < 0.05)},
    }

    print("\n" + "=" * 64)
    print("AUDIO SEGMENTATION-GAP LEAKAGE, PRICED (ensemble soft-vote)")
    print("=" * 64)
    print(json.dumps(rep["headline"], indent=2))

    (OUT / "gap_leakage_price.json").write_text(json.dumps(rep, indent=2))
    print(f"\nwrote {(OUT / 'gap_leakage_price.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
