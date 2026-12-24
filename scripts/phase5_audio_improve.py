#!/usr/bin/env python3
"""Phase 5c: can the acoustic model be improved, and does that change fusion?

Phase 5a's audio-only model reached QWK +0.1924 from 174 mean/SD features, and
fusion added nothing significant. Two candidate explanations were recorded:
representation loss from aggregation, and dimensionality cost. This script tests
both.

  v1            174 features: mean and SD per parameter.
  v2            789 features: + percentiles, per-third means, and arc
                (last third minus first), all leakage-screened.
  v2 + select   the same, with univariate selection INSIDE each fold, so the
                selector never sees the test split. Tested at several k, since
                789 features on 1,852 talks cannot be fitted raw.

If v2+select beats v1, the phase 5a null was about our aggregation. If it does
not, aggregated prosody genuinely carries little beyond language here, and the
paper can say so with evidence rather than a caveat.

Run:  python scripts/phase5_audio_improve.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, cohen_kappa_score, mean_absolute_error
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import ttest_rel

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase5"
SEEDS = [42, 43, 44, 45]
FOLDS = 5
ORD = {"Low": 0, "Medium": 1, "High": 2}


def run(X, y, groups, k=None):
    steps = [("imp", SimpleImputer(strategy="median")),
             ("sc", StandardScaler())]
    if k:
        # inside the pipeline, so selection is refitted per fold on train only
        steps.append(("sel", SelectKBest(f_classif, k=min(k, X.shape[1]))))
    acc, qwk, mae = [], [], []
    yo = y.map(ORD).to_numpy()
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            mdl = Pipeline(steps + [("clf", HistGradientBoostingClassifier(
                random_state=seed))])
            mdl.fit(X.iloc[tr], y.iloc[tr])
            p = mdl.predict(X.iloc[te])
            po = pd.Series(p).map(ORD).to_numpy()
            acc.append(accuracy_score(y.iloc[te], p))
            qwk.append(cohen_kappa_score(yo[te], po, weights="quadratic"))
            mae.append(mean_absolute_error(yo[te], po))
    return {"accuracy": float(np.mean(acc)), "acc_std": float(np.std(acc)),
            "qwk": float(np.mean(qwk)), "mae": float(np.mean(mae)),
            "_acc": acc, "_qwk": qwk}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    v1 = pd.read_csv(PROC / "acoustic_features.csv")
    v2 = pd.read_csv(PROC / "acoustic_features_v2.csv")
    base = d[["talk_id", "speaker", "engagement_label"]]
    m = (base.merge(tf, on="talk_id").merge(v1, on="talk_id", suffixes=("", "_v1"))
         .merge(v2, on="talk_id", suffixes=("", "_v2")))
    m = m.dropna(subset=["engagement_label"]).reset_index(drop=True)
    tc = [c for c in tf.columns if c != "talk_id"]
    c1 = [c for c in v1.columns if c != "talk_id" and c in m.columns]
    c2 = [c for c in v2.columns if c != "talk_id" and c in m.columns]
    y, g = m.engagement_label, m.speaker
    print(f"talks {len(m)}   text {len(tc)}   v1 {len(c1)}   v2 {len(c2)}")

    res, cfg = {}, []
    cfg.append(("text_only", m[tc], None))
    cfg.append(("audio_v1", m[c1], None))
    cfg.append(("audio_v2_raw", m[c2], None))
    for k in (50, 100, 200, 400):
        cfg.append((f"audio_v2_top{k}", m[c2], k))
    cfg.append(("fused_v1", m[tc + c1], None))
    for k in (100, 200):
        cfg.append((f"fused_v2_top{k}", m[tc + c2], k))

    print("\n(HistGradientBoosting, speaker-disjoint, 5 folds x 4 seeds)")
    for name, X, k in cfg:
        r = run(X, y, g, k)
        res[name] = r
        print(f"  {name:<20} feats={X.shape[1]:>4}"
              f"{'  k='+str(k) if k else '       '}"
              f"  acc {r['accuracy']:.4f}+/-{r['acc_std']:.4f}"
              f"  QWK {r['qwk']:+.4f}  MAE {r['mae']:.4f}")

    best_a = max((n for n in res if n.startswith("audio")),
                 key=lambda n: res[n]["qwk"])
    best_f = max((n for n in res if n.startswith("fused")),
                 key=lambda n: res[n]["qwk"])
    print(f"\n  best audio-only : {best_a}  QWK {res[best_a]['qwk']:+.4f}")
    print(f"  best fused      : {best_f}  QWK {res[best_f]['qwk']:+.4f}")

    tests = {}
    for nm, a, b in [("best_audio_vs_v1", "audio_v1", best_a),
                     ("best_fused_vs_text", "text_only", best_f),
                     ("best_fused_vs_fused_v1", "fused_v1", best_f)]:
        t, p = ttest_rel(res[b]["_qwk"], res[a]["_qwk"])
        tests[nm] = {"qwk_diff": round(res[b]["qwk"] - res[a]["qwk"], 4),
                     "t": round(float(t), 3), "p": round(float(p), 5),
                     "significant": bool(p < 0.05)}
        print(f"  {nm:<24} dQWK {tests[nm]['qwk_diff']:+.4f}  p={tests[nm]['p']:.5f}"
              f"{'  SIG' if tests[nm]['significant'] else '  n.s.'}")

    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
             for k, v in res.items()}
    (OUT / "audio_improvement.json").write_text(json.dumps(
        {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
         "n_talks": int(len(m)), "results": clean, "tests": tests,
         "best_audio": best_a, "best_fused": best_f}, indent=2))
    pd.DataFrame(clean).T.to_csv(OUT / "audio_improvement.csv")
    print(f"\nwrote {(OUT/'audio_improvement.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
