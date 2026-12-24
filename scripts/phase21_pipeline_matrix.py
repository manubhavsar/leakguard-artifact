#!/usr/bin/env python3
"""Phase 21: how far can accuracy honestly go, per pipeline and per task?

Two questions get conflated when someone asks for "70% accuracy":

  Which task?      Three-class Low/Med/High has a 33.3% chance floor. Binary
                   High-vs-Low drops the ambiguous middle third and has a 50%
                   floor. The same model scores far higher on the second, and
                   the difference is arithmetic, not improvement.

  Which pipeline?  Text, audio, or both. The modality ablation answered this
                   for one model on one task; this runs the full matrix.

So: {text, audio, fused} x {3-class, binary} x six model families, under the
same speaker-disjoint repeated CV the rest of the paper uses, plus a tuned
variant of the strongest family per cell to check that nothing is being left
on the table by defaults.

The point is to establish the honest ceiling, not to reach a target. Any
number here that looks large should be read against its chance floor, which
is printed beside it for that reason.

Run:  python scripts/phase21_pipeline_matrix.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              RandomForestClassifier, VotingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase21"

SEEDS = [42, 43]
FOLDS = 5
ORD = {"Low": 0, "Medium": 1, "High": 2}


def pipe(clf):
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()), ("clf", clf)])


def families(seed: int) -> dict:
    base = {
        "logistic_regression": pipe(LogisticRegression(max_iter=3000,
                                                       random_state=seed)),
        "svm_rbf": pipe(SVC(probability=True, random_state=seed)),
        "random_forest": pipe(RandomForestClassifier(n_estimators=400,
                                                     random_state=seed,
                                                     n_jobs=-1)),
        "hist_gradient_boosting": pipe(
            HistGradientBoostingClassifier(random_state=seed)),
        "mlp": pipe(MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600,
                                  random_state=seed)),
    }
    base["ensemble_soft_vote"] = Pipeline([
        ("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
        ("clf", VotingClassifier(estimators=[
            ("lr", LogisticRegression(max_iter=3000, random_state=seed)),
            ("rf", RandomForestClassifier(n_estimators=400, random_state=seed,
                                          n_jobs=-1)),
            ("hgb", HistGradientBoostingClassifier(random_state=seed)),
        ], voting="soft", n_jobs=1))])
    return base


def evaluate(X, y, groups, binary: bool) -> dict:
    """Repeated speaker-disjoint CV. Returns per-family accuracy and AUC."""
    res = {}
    yo = None if binary else y.map(ORD).to_numpy()
    for name in families(SEEDS[0]):
        accs, aucs, qwks = [], [], []
        for seed in SEEDS:
            cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True,
                                      random_state=seed)
            for tr, te in cv.split(X, y, groups):
                m = families(seed)[name]
                m.fit(X.iloc[tr], y.iloc[tr])
                pred = m.predict(X.iloc[te])
                accs.append(accuracy_score(y.iloc[te], pred))
                if binary:
                    try:
                        p = m.predict_proba(X.iloc[te])[:, 1]
                        aucs.append(roc_auc_score(
                            (y.iloc[te] == m.classes_[1]).astype(int), p))
                    except Exception:                      # noqa: BLE001
                        pass
                else:
                    qwks.append(cohen_kappa_score(
                        yo[te], pd.Series(pred).map(ORD).to_numpy(),
                        weights="quadratic"))
        res[name] = {
            "accuracy": round(float(np.mean(accs)), 4),
            "accuracy_std": round(float(np.std(accs)), 4),
            "auc": round(float(np.mean(aucs)), 4) if aucs else None,
            "qwk": round(float(np.mean(qwks)), 4) if qwks else None,
        }
    return res


def tuned_best(X, y, groups, binary: bool) -> dict:
    """Give the strongest flexible family a real hyperparameter budget, so the
    ceiling is not an artifact of defaults."""
    # Pass the splitter itself plus groups at fit time. Handing .split() in
    # directly yields a generator, which joblib cannot pickle to workers.
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEEDS[0])
    grid = {"clf__max_leaf_nodes": [15, 31, 63, 127],
            "clf__learning_rate": [0.02, 0.05, 0.1, 0.2],
            "clf__min_samples_leaf": [5, 10, 20, 40],
            "clf__l2_regularization": [0.0, 0.1, 1.0],
            "clf__max_iter": [150, 300, 500]}
    search = RandomizedSearchCV(
        pipe(HistGradientBoostingClassifier(random_state=SEEDS[0])),
        grid, n_iter=25, cv=cv, scoring="accuracy",
        random_state=SEEDS[0], n_jobs=-1)
    search.fit(X, y, groups=groups)
    return {"best_accuracy_inner_cv": round(float(search.best_score_), 4),
            "best_params": {k: v for k, v in search.best_params_.items()}}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    af = pd.read_csv(PROC / "acoustic_features.csv")

    base = d[["talk_id", "speaker", "engagement_label"]]
    m = (base.merge(tf, on="talk_id").merge(af, on="talk_id")
         .dropna(subset=["engagement_label"]).reset_index(drop=True))
    tcols = [c for c in tf.columns if c != "talk_id"]
    acols = [c for c in af.columns if c != "talk_id"]
    print(f"talks with text+audio: {len(m)}  "
          f"(text {len(tcols)}, audio {len(acols)})", flush=True)

    pipelines = {"text": tcols, "audio": acols, "fused": tcols + acols}
    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "n_talks": int(len(m)),
              "protocol": f"speaker-disjoint StratifiedGroupKFold, "
                          f"{FOLDS} folds x {len(SEEDS)} seeds",
              "results": {}}

    for task in ("three_class", "binary_high_vs_low"):
        if task == "three_class":
            sub, y = m, m["engagement_label"]
            floor = float(y.value_counts(normalize=True).max())
        else:
            sub = m[m["engagement_label"] != "Medium"].reset_index(drop=True)
            y = sub["engagement_label"]
            floor = float(y.value_counts(normalize=True).max())
        g = sub["speaker"]
        print(f"\n{'='*64}\n{task}   n={len(sub)}   chance floor={floor:.4f}\n{'='*64}", flush=True)
        report["results"][task] = {"n": int(len(sub)),
                                   "chance_floor": round(floor, 4),
                                   "pipelines": {}}
        for pname, cols in pipelines.items():
            res = evaluate(sub[cols], y, g, binary=(task != "three_class"))
            best = max(res, key=lambda k: res[k]["accuracy"])
            print(f"\n  {pname.upper()} ({len(cols)} features)")
            for k, v in res.items():
                extra = (f" AUC {v['auc']:.4f}" if v["auc"]
                         else f" QWK {v['qwk']:+.4f}" if v["qwk"] else "")
                print(f"    {k:<24} acc {v['accuracy']:.4f} "
                      f"+/-{v['accuracy_std']:.4f}{extra}", flush=True)
            print(f"    -> best {best} at {res[best]['accuracy']:.4f} "
                  f"(lift over chance {res[best]['accuracy']-floor:+.4f})", flush=True)
            (OUT / "pipeline_matrix.json").write_text(json.dumps(report, indent=2))
            report["results"][task]["pipelines"][pname] = {
                "n_features": len(cols), "by_model": res,
                "best_model": best, "best_accuracy": res[best]["accuracy"],
                "lift_over_chance": round(res[best]["accuracy"] - floor, 4)}

        # tuned ceiling on the strongest pipeline for this task
        bestp = max(report["results"][task]["pipelines"],
                    key=lambda p: report["results"][task]["pipelines"][p]["best_accuracy"])
        print(f"\n  tuning {bestp} for a ceiling check...")
        try:
            t = tuned_best(sub[pipelines[bestp]], y, g,
                           binary=(task != "three_class"))
            print(f"    tuned inner-CV accuracy "
                  f"{t['best_accuracy_inner_cv']:.4f}", flush=True)
            report["results"][task]["tuned_ceiling"] = {"pipeline": bestp, **t}
        except Exception as exc:                            # noqa: BLE001
            print(f"    tuning failed ({type(exc).__name__}); "
                  f"default-hyperparameter results above stand", flush=True)
            report["results"][task]["tuned_ceiling"] = {
                "pipeline": bestp, "error": f"{type(exc).__name__}: {exc}"[:200]}
        (OUT / "pipeline_matrix.json").write_text(json.dumps(report, indent=2))

    (OUT / "pipeline_matrix.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {(OUT / 'pipeline_matrix.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
