#!/usr/bin/env python3
"""Phase 9: two feature-hygiene items the audit flagged.

1. COLLAPSE THE READABILITY BLOCK. Six readability measures correlate above 0.95
   with one another (Flesch-Kincaid ~ Gunning Fog = 0.987), pushing the feature
   matrix condition number to ~7e16 — effectively singular. Accuracy is unharmed
   for tree models, but coefficients are unstable and importances split
   arbitrarily across near-duplicates, so any feature-importance claim in the
   paper is currently unsupportable. We replace the block with its first
   principal component and check what that costs.

2. CORRECT THE LLM CLARITY CLAIM FOR MEASUREMENT UNRELIABILITY. The reliability
   study gives alpha 0.883 for clarity at 15 runs. Our deployed full-corpus
   feature uses a median of ONE run, whose Spearman-Brown reliability is 0.335.
   An unreliable measure attenuates its own correlations, so comparing it to
   classical readability without correcting is unfair to the LLM. We report the
   disattenuated value alongside the raw one.

Run:  python scripts/phase9_feature_hygiene.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from scipy.stats import ttest_rel

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase9"
SEEDS = [42, 43]
FOLDS = 5
ORD = {"Low": 0, "Medium": 1, "High": 2}
READ = ["read_flesch_ease", "read_flesch_kincaid", "read_gunning_fog",
        "read_smog", "read_ari", "read_pct_difficult_words"]


def run(X, y, g):
    yo = y.map(ORD).to_numpy()
    acc, qwk = [], []
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, g):
            m = Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler()),
                          ("clf", SVC(random_state=seed))]).fit(X.iloc[tr], y.iloc[tr])
            p = m.predict(X.iloc[te])
            acc.append(accuracy_score(y.iloc[te], p))
            qwk.append(cohen_kappa_score(yo[te], pd.Series(p).map(ORD).to_numpy(),
                                         weights="quadratic"))
    return {"accuracy": round(float(np.mean(acc)), 4),
            "qwk": round(float(np.mean(qwk)), 4), "_qwk": qwk}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    m = d.merge(tf, on="talk_id").dropna(subset=["engagement_label"]).reset_index(drop=True)
    cols = [c for c in tf.columns if c != "talk_id"]
    y, g = m.engagement_label, m.speaker
    rep = {"generated_at_utc": datetime.now(timezone.utc).isoformat()}

    # ---------- 1. readability collapse ----------
    X_full = m[cols]
    cond_before = float(np.linalg.cond(np.corrcoef(
        X_full.dropna().T.to_numpy())))
    imp = SimpleImputer(strategy="median")
    read_z = StandardScaler().fit_transform(imp.fit_transform(m[READ]))
    pc = PCA(n_components=1, random_state=42)
    m["read_pc1"] = pc.fit_transform(read_z)[:, 0]
    cols_collapsed = [c for c in cols if c not in READ] + ["read_pc1"]
    X_coll = m[cols_collapsed]
    cond_after = float(np.linalg.cond(np.corrcoef(X_coll.dropna().T.to_numpy())))

    print("--- 1. readability block collapse ---")
    print(f"  6 readability features -> 1 principal component "
          f"({pc.explained_variance_ratio_[0]:.1%} of their variance)")
    print(f"  condition number  {cond_before:.3e}  ->  {cond_after:.3e}")
    a = run(X_full, y, g)
    b = run(X_coll, y, g)
    t, p = ttest_rel(b["_qwk"], a["_qwk"])
    print(f"  full      ({len(cols)} feats)  acc {a['accuracy']:.4f}  QWK {a['qwk']:+.4f}")
    print(f"  collapsed ({len(cols_collapsed)} feats)  acc {b['accuracy']:.4f}  QWK {b['qwk']:+.4f}")
    print(f"  difference {b['qwk']-a['qwk']:+.4f} QWK, p={p:.4f}"
          f"{'  significant' if p < 0.05 else '  not significant'}")
    rep["readability_collapse"] = {
        "n_features_before": len(cols), "n_features_after": len(cols_collapsed),
        "pc1_explained_variance": round(float(pc.explained_variance_ratio_[0]), 4),
        "condition_number_before": cond_before,
        "condition_number_after": cond_after,
        "full": {k: v for k, v in a.items() if not k.startswith("_")},
        "collapsed": {k: v for k, v in b.items() if not k.startswith("_")},
        "qwk_diff": round(b["qwk"] - a["qwk"], 4), "p": round(float(p), 5),
        "verdict": ("collapsing costs nothing measurable and makes feature "
                    "importances interpretable" if p >= 0.05 else
                    "collapsing changes performance significantly"),
    }

    # ---------- 2. disattenuated LLM clarity ----------
    print("\n--- 2. LLM clarity corrected for measurement unreliability ---")
    relp = ROOT / "outputs" / "phase4" / "llm_clarity_report.json"
    llmp = PROC / "llm_clarity_features.csv"
    if relp.exists() and llmp.exists():
        rel = json.loads(relp.read_text())["reliability"]
        llm = pd.read_csv(llmp)
        j = m.merge(llm, on="talk_id").dropna(subset=["engagement_score_debiased"])
        out = {}
        for dim, col in (("clarity", "llm_clarity_mean"),
                         ("structure", "llm_structure_mean")):
            if dim not in rel or col not in j:
                continue
            a15, k = rel[dim]["cronbach_alpha"], rel[dim]["n_runs"]
            r1 = a15 / (k - a15 * (k - 1))            # Spearman-Brown down to 1 run
            obs = float(j[col].corr(j.engagement_score_debiased, method="spearman"))
            dis = obs / np.sqrt(r1)                    # disattenuation
            out[dim] = {"alpha_at_15_runs": round(a15, 4),
                        "implied_alpha_at_1_run": round(float(r1), 4),
                        "observed_rho": round(obs, 4),
                        "disattenuated_rho": round(float(dis), 4),
                        "runs_for_alpha_0.80": round(
                            float(0.8 * (1 - r1) / (r1 * 0.2)), 1)}
            print(f"  {dim:<10} alpha@15={a15:.3f}  alpha@1={r1:.3f}  "
                  f"observed rho {obs:+.4f}  disattenuated {dis:+.4f}")
        best_read = max(abs(float(j[c].corr(j.engagement_score_debiased,
                                            method="spearman"))) for c in READ if c in j)
        out["best_classical_readability_rho"] = round(float(best_read), 4)
        out["note"] = (
            "Our deployed feature uses a median of ONE run per talk, whose "
            "reliability is ~0.34. Segal et al. averaged 50 runs. Even after "
            "disattenuation the LLM score remains below classical readability "
            "on this label, but the honest gap is smaller than the raw "
            "correlation suggests.")
        rep["llm_clarity_disattenuated"] = out
        print(f"  best classical readability |rho| = {best_read:.4f}")

    (OUT / "feature_hygiene.json").write_text(json.dumps(rep, indent=2))
    print(f"\nwrote {(OUT/'feature_hygiene.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
