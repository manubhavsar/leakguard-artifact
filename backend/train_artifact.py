#!/usr/bin/env python3
"""Fit the final model on the full corpus and save it for serving.

The configuration is the one phase 6 nested tuning selected: SVM-RBF at default
settings over handcrafted text features. Text-only is deliberate for the served
model -- audio adds +0.023 QWK (§6.3) but requires the whole TED-LIUM extraction
path, and the ablation showing that trade-off is in the paper.

Cross-validated performance is measured here too, and stored alongside the model,
so the artifact carries its own honest expectation rather than being served with
a number quoted from somewhere else.

Run:  python backend/train_artifact.py
"""
from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
ORD = {"Low": 0, "Medium": 1, "High": 2}


def main() -> int:
    MODELS.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    m = d.merge(tf, on="talk_id").dropna(subset=["engagement_label"]).reset_index(drop=True)
    cols = [c for c in tf.columns if c != "talk_id"]
    X, y, g = m[cols], m.engagement_label, m.speaker
    print(f"talks {len(m)}  features {len(cols)}")

    def pipe():
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler()),
                         ("clf", SVC(random_state=42, probability=False))])

    acc, qwk = [], []
    yo = y.map(ORD).to_numpy()
    for seed in (42, 43):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, g):
            mdl = pipe().fit(X.iloc[tr], y.iloc[tr])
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
    dump({"pipeline": final, "features": cols, "classes": list(final.classes_)},
         MODELS / "engagement_text.joblib")
    meta = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_talks": int(len(m)), "n_features": len(cols),
        "model": "SVC(rbf, defaults) over handcrafted text features",
        "selected_by": "phase 6 nested tuning",
        "performance": perf,
        "caveat": ("Trained on TED talks: English, rehearsed, professionally "
                   "produced. Section 6.7 shows topic dependence, so predictions "
                   "outside that register should not be trusted without "
                   "domain-specific validation."),
    }
    (MODELS / "engagement_text.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote models/engagement_text.joblib and .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
