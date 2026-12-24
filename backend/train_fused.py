#!/usr/bin/env python3
"""Fit and save the fused (text + acoustic) model for the live app.

Configuration matches the best fused result found in scripts/phase5_audio_improve.py:
HistGradientBoosting over text(70) + screened-acoustic(174) features, which
reached 0.4885 accuracy / QWK +0.3668 in the paper's evaluation (the best
single configuration in that study). Kept separate from
backend/train_artifact.py (the text-only model, still used when no usable
audio is available) rather than replacing it.

Run:  python backend/train_fused.py
"""
from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
ORD = {"Low": 0, "Medium": 1, "High": 2}


def main() -> int:
    MODELS.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    af = pd.read_csv(PROC / "acoustic_features.csv")
    m = (d.merge(tf, on="talk_id").merge(af, on="talk_id")
         .dropna(subset=["engagement_label"]).reset_index(drop=True))
    text_cols = [c for c in tf.columns if c != "talk_id"]
    audio_cols = [c for c in af.columns if c != "talk_id"]
    cols = text_cols + audio_cols
    X, y, g = m[cols], m.engagement_label, m.speaker
    print(f"talks {len(m)}  text {len(text_cols)}  audio {len(audio_cols)}")

    def pipe():
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("clf", HistGradientBoostingClassifier(random_state=42))])

    acc, qwk = [], []
    yo = y.map(ORD).to_numpy()
    for seed in (42, 43):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, g):
            mdl = Pipeline([("imp", SimpleImputer(strategy="median")),
                            ("clf", HistGradientBoostingClassifier(random_state=seed))])
            mdl.fit(X.iloc[tr], y.iloc[tr])
            p = mdl.predict(X.iloc[te])
            acc.append(accuracy_score(y.iloc[te], p))
            qwk.append(cohen_kappa_score(yo[te], pd.Series(p).map(ORD).to_numpy(),
                                         weights="quadratic"))
    perf = {"cv_accuracy": round(float(np.mean(acc)), 4),
            "cv_accuracy_std": round(float(np.std(acc)), 4),
            "cv_qwk": round(float(np.mean(qwk)), 4),
            "majority_baseline": round(float(y.value_counts(normalize=True).max()), 4)}
    print(f"speaker-disjoint CV: acc {perf['cv_accuracy']:.4f} "
          f"QWK {perf['cv_qwk']:+.4f}  (baseline {perf['majority_baseline']:.4f})")

    final = pipe().fit(X, y)
    dump({"pipeline": final, "text_features": text_cols,
         "audio_features": audio_cols, "classes": list(final.classes_)},
         MODELS / "engagement_fused.joblib")
    meta = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_talks": int(len(m)), "n_text_features": len(text_cols),
        "n_audio_features": len(audio_cols),
        "model": "HistGradientBoosting(defaults) over text + screened acoustic features",
        "selected_by": "phase 5 audio-improvement experiment (best fused config)",
        "performance": perf,
        "caveat": ("Trained on recorded conference presentations, English, "
                   "professionally produced. Audio features require at least "
                   "8 usable speech segments to be reliable; shorter clips "
                   "fall back to the text-only model."),
    }
    (MODELS / "engagement_fused.json").write_text(json.dumps(meta, indent=2))
    print("wrote models/engagement_fused.joblib and .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
