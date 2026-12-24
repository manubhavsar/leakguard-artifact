#!/usr/bin/env python3
"""Phase 6: hyperparameter tuning — every result so far used library defaults.

Nothing in this project has been tuned. Every accuracy reported to date comes
from scikit-learn's out-of-the-box settings, which is fine for comparing
conditions against each other (the handicap is identical everywhere) but
understates the achievable number.

Tuning is done as NESTED cross-validation: the search runs inside each outer
training fold only, and the outer test fold is never seen by the search. Tuning
on the full data and then reporting cross-validated scores would be a leak, and
a common one.

Reports tuned vs default side by side, so the gain from tuning is visible rather
than absorbed into a headline.

Run:  python scripts/phase6_tuning.py [--features text|text_emb|fused]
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
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase6"
SEEDS = [42, 43]
FOLDS = 5
INNER_FOLDS = 3
N_ITER = 25
ORD = {"Low": 0, "Medium": 1, "High": 2}

GRIDS = {
    "hist_gradient_boosting": (
        HistGradientBoostingClassifier(random_state=42),
        {"clf__learning_rate": [0.02, 0.05, 0.1, 0.2],
         "clf__max_iter": [150, 300, 500],
         "clf__max_leaf_nodes": [15, 31, 63],
         "clf__min_samples_leaf": [10, 20, 40],
         "clf__l2_regularization": [0.0, 0.1, 1.0]}),
    "random_forest": (
        RandomForestClassifier(random_state=42, n_jobs=-1),
        {"clf__n_estimators": [300, 600],
         "clf__max_depth": [None, 10, 20, 40],
         "clf__min_samples_leaf": [1, 2, 5, 10],
         "clf__max_features": ["sqrt", "log2", 0.3]}),
    "logistic_regression": (
        LogisticRegression(max_iter=4000, random_state=42),
        {"clf__C": [0.01, 0.1, 0.3, 1.0, 3.0, 10.0],
         "clf__penalty": ["l2"], "clf__class_weight": [None, "balanced"]}),
    "svm_rbf": (
        SVC(random_state=42),
        {"clf__C": [0.5, 1.0, 3.0, 10.0],
         "clf__gamma": ["scale", "auto", 0.01, 0.001],
         "clf__class_weight": [None, "balanced"]}),
}


def load(which: str):
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    m = d.merge(tf, on="talk_id")
    cols = [c for c in tf.columns if c != "talk_id"]
    if which in ("text_emb", "fused"):
        p = PROC / "text_embeddings.csv"
        if p.exists():
            em = pd.read_csv(p)
            m = m.merge(em, on="talk_id")
            cols += [c for c in em.columns if c != "talk_id"]
    if which == "fused":
        p = PROC / "acoustic_features.csv"
        if p.exists():
            ac = pd.read_csv(p)
            m = m.merge(ac, on="talk_id")
            cols += [c for c in ac.columns if c != "talk_id"]
    m = m.dropna(subset=["engagement_label"]).reset_index(drop=True)
    return m, cols


def run(X, y, groups, est, grid=None):
    """Nested CV when grid is given: search inside the training fold only."""
    yo = y.map(ORD).to_numpy()
    acc, qwk, chosen = [], [], []
    for seed in SEEDS:
        outer = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True,
                                     random_state=seed)
        for tr, te in outer.split(X, y, groups):
            pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                             ("sc", StandardScaler()), ("clf", est)])
            if grid:
                inner = StratifiedGroupKFold(n_splits=INNER_FOLDS, shuffle=True,
                                             random_state=seed)
                search = RandomizedSearchCV(
                    pipe, grid, n_iter=N_ITER, scoring="accuracy",
                    # list(), not the generator: joblib cannot pickle a
                    # generator to its workers (PicklingError at n_jobs=-1)
                    cv=list(inner.split(X.iloc[tr], y.iloc[tr],
                                        groups.iloc[tr])),
                    random_state=seed, n_jobs=-1, refit=True)
                search.fit(X.iloc[tr], y.iloc[tr])
                mdl = search.best_estimator_
                chosen.append({k.replace("clf__", ""): v
                               for k, v in search.best_params_.items()})
            else:
                pipe.fit(X.iloc[tr], y.iloc[tr])
                mdl = pipe
            p = mdl.predict(X.iloc[te])
            po = pd.Series(p).map(ORD).to_numpy()
            acc.append(accuracy_score(y.iloc[te], p))
            qwk.append(cohen_kappa_score(yo[te], po, weights="quadratic"))
    return {"accuracy": round(float(np.mean(acc)), 4),
            "acc_std": round(float(np.std(acc)), 4),
            "qwk": round(float(np.mean(qwk)), 4),
            "example_params": chosen[:3]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="text_emb",
                    choices=["text", "text_emb", "fused"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    m, cols = load(args.features)
    X, y, g = m[cols], m.engagement_label, m.speaker
    print(f"feature set: {args.features}   talks {len(m)}   features {len(cols)}")
    print(f"nested CV: {FOLDS} outer x {len(SEEDS)} seeds, "
          f"{INNER_FOLDS} inner folds, {N_ITER} candidates\n")

    res = {}
    for name, (est, grid) in GRIDS.items():
        d0 = run(X, y, g, est, None)
        d1 = run(X, y, g, est, grid)
        res[name] = {"default": d0, "tuned": d1,
                     "acc_gain": round(d1["accuracy"] - d0["accuracy"], 4),
                     "qwk_gain": round(d1["qwk"] - d0["qwk"], 4)}
        print(f"  {name:<24} default acc {d0['accuracy']:.4f} QWK {d0['qwk']:+.4f}"
              f"   tuned acc {d1['accuracy']:.4f} QWK {d1['qwk']:+.4f}"
              f"   ({res[name]['acc_gain']:+.4f} acc)")

    best = max(res, key=lambda k: res[k]["tuned"]["qwk"])
    print(f"\n  best tuned model: {best}  "
          f"acc {res[best]['tuned']['accuracy']:.4f}  "
          f"QWK {res[best]['tuned']['qwk']:+.4f}")
    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "feature_set": args.features, "n_talks": int(len(m)),
               "n_features": len(cols),
               "protocol": (f"nested CV, {FOLDS} outer x {len(SEEDS)} seeds, "
                            f"{INNER_FOLDS} inner, {N_ITER} random candidates"),
               "results": res, "best_model": best}
    (OUT / f"tuning_{args.features}.json").write_text(json.dumps(payload, indent=2))
    print(f"wrote {(OUT/f'tuning_{args.features}.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
