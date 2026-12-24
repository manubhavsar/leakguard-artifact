#!/usr/bin/env python3
"""Phase 15: uncertainty bands for the headline system-performance numbers.

Table 1 reported point estimates (0.5147 accuracy, 0.4340 QWK) with no
uncertainty, flagged in review. phase6_tuning.py already computed accuracy's
std (0.0299) for the default SVM-RBF on text+embeddings but never saved QWK's
std or a CI for either. This reruns exactly that same config -- default
SVC(), text+embeddings features, identical StratifiedGroupKFold protocol
(5 outer folds x 2 seeds = 10 estimates) -- purely to capture per-fold QWK
alongside accuracy, so Table 1 can report both with real uncertainty rather
than bare points. The point estimate is expected to reproduce 0.5147 exactly
(same seeds, same folds, same data) -- this is not a new experiment, just
instrumentation the original run didn't save.

Run:  python scripts/phase15_system_uncertainty.py
"""
from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase15"

SEEDS = [42, 43]
FOLDS = 5
ORD = {"Low": 0, "Medium": 1, "High": 2}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    em = pd.read_csv(PROC / "text_embeddings.csv")
    m = d.merge(tf, on="talk_id").merge(em, on="talk_id")
    m = m.dropna(subset=["engagement_label"]).reset_index(drop=True)
    cols = [c for c in tf.columns if c != "talk_id"] + \
           [c for c in em.columns if c != "talk_id"]
    X, y, g = m[cols], m["engagement_label"], m["speaker"]
    yo = y.map(ORD).to_numpy()
    print(f"talks={len(m)}  features={len(cols)}  "
          f"protocol: {FOLDS} folds x {len(SEEDS)} seeds = {FOLDS*len(SEEDS)} estimates")

    acc, qwk = [], []
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, g):
            mdl = Pipeline([("sc", StandardScaler()), ("clf", SVC(random_state=42))])
            mdl.fit(X.iloc[tr], y.iloc[tr])
            pred = mdl.predict(X.iloc[te])
            po = pd.Series(pred).map(ORD).to_numpy()
            acc.append(accuracy_score(y.iloc[te], pred))
            qwk.append(cohen_kappa_score(yo[te], po, weights="quadratic"))

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_talks": int(len(m)), "n_features": len(cols),
        "protocol": f"{FOLDS} outer folds x {len(SEEDS)} seeds, SVC default, text+embeddings",
        "note": "reproduces phase6_tuning.py's default svm_rbf point estimate; adds QWK std/CI not saved there",
        "accuracy": {"mean": round(float(np.mean(acc)), 4), "std": round(float(np.std(acc)), 4),
                     "ci95": [round(float(np.percentile(acc, 2.5)), 4),
                              round(float(np.percentile(acc, 97.5)), 4)],
                     "values": [round(float(v), 4) for v in acc]},
        "qwk": {"mean": round(float(np.mean(qwk)), 4), "std": round(float(np.std(qwk)), 4),
                "ci95": [round(float(np.percentile(qwk, 2.5)), 4),
                         round(float(np.percentile(qwk, 97.5)), 4)],
                "values": [round(float(v), 4) for v in qwk]},
    }
    print(json.dumps({k: v for k, v in result.items() if k in ("accuracy", "qwk")}, indent=2))
    (OUT / "system_uncertainty.json").write_text(json.dumps(result, indent=2))
    print(f"\nwrote {(OUT / 'system_uncertainty.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
