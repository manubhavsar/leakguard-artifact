#!/usr/bin/env python3
"""Phase 5: modality ablation — what does prosody add over language?

The question the literature cannot currently answer, because the one paper with
both modalities on TED (Tanveer et al., arXiv:1906.03940) is no longer
reproducible. Here text and audio describe the SAME 1,854 talks under ONE label,
so the comparison is clean.

Protocol, tightened per docs/AUDIT.md:
  * Speaker-disjoint folds. 24.5% of the corpus is repeat speakers.
  * REPEATED CV (5 folds x 4 seeds = 20 estimates). Five folds could not detect
    a 2.6 pp effect; the audit found p=0.122 on a difference that mattered.
  * QWK and MAE alongside accuracy, because the target is ordinal and 13% of
    talks sit within +/-0.02 of a tertile cutpoint, where accuracy punishes a
    near-boundary miss as harshly as calling Low High.
  * Regression on the CONTINUOUS score too, so the headline does not depend on
    the binning at all, and to compare against Segal et al.'s R^2 = 0.29.
  * Scaling inside the fold; imputation inside the fold.

Conditions include acoustic features BEFORE and AFTER the leakage screen, so the
screen's cost in accuracy is reported rather than hidden.

Run:  python scripts/phase5_modality_ablation.py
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
                              RandomForestClassifier, RandomForestRegressor,
                              VotingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             mean_absolute_error)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from scipy.stats import spearmanr, ttest_rel

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase5"

SEEDS = [42, 43, 44, 45]
FOLDS = 5
ORDER = ["Low", "Medium", "High"]
ORD = {k: i for i, k in enumerate(ORDER)}


def pipe(clf):
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()), ("clf", clf)])


def models(seed: int) -> dict:
    base = {
        "logistic_regression": pipe(LogisticRegression(max_iter=3000,
                                                       random_state=seed)),
        "svm_rbf": pipe(SVC(random_state=seed)),
        "random_forest": pipe(RandomForestClassifier(
            n_estimators=400, random_state=seed, n_jobs=-1)),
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
            ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600,
                                  random_state=seed)),
        ], voting="soft", n_jobs=1))])
    return base


def evaluate(X, y, groups, tag):
    """Repeated speaker-disjoint CV. Returns per-model metric distributions."""
    yo = y.map(ORD).to_numpy()
    res = {}
    print(f"\n=== {tag} ===")
    print(f"  n={len(X)}  features={X.shape[1]}")
    for name in models(SEEDS[0]):
        acc, f1, qwk, mae = [], [], [], []
        for seed in SEEDS:
            cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True,
                                      random_state=seed)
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
            "f1_macro": {"mean": round(float(np.mean(f1)), 4),
                         "std": round(float(np.std(f1)), 4)},
            "qwk": {"mean": round(float(np.mean(qwk)), 4),
                    "std": round(float(np.std(qwk)), 4)},
            "mae": {"mean": round(float(np.mean(mae)), 4),
                    "std": round(float(np.std(mae)), 4)},
        }
        r = res[name]
        print(f"  {name:<24} acc {r['accuracy']['mean']:.4f}+/-{r['accuracy']['std']:.4f}"
              f"  QWK {r['qwk']['mean']:+.4f}  MAE {r['mae']['mean']:.4f}"
              f"  F1 {r['f1_macro']['mean']:.4f}")
    return res


def regress(X, ycont, groups, tag):
    """Regression on the continuous score: binning-independent, and directly
    comparable to Segal et al.'s R^2."""
    rhos, r2s = [], []
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        strat = pd.qcut(ycont, 3, labels=False, duplicates="drop")
        for tr, te in cv.split(X, strat, groups):
            m = Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler()),
                          ("rf", RandomForestRegressor(n_estimators=300,
                                                       random_state=seed,
                                                       n_jobs=-1))])
            m.fit(X.iloc[tr], ycont.iloc[tr])
            p = m.predict(X.iloc[te])
            rhos.append(spearmanr(ycont.iloc[te], p).statistic)
            ss_res = float(np.sum((ycont.iloc[te] - p) ** 2))
            ss_tot = float(np.sum((ycont.iloc[te] - ycont.iloc[tr].mean()) ** 2))
            r2s.append(1 - ss_res / ss_tot)
    out = {"spearman_rho": {"mean": round(float(np.mean(rhos)), 4),
                            "std": round(float(np.std(rhos)), 4)},
           "r2": {"mean": round(float(np.mean(r2s)), 4),
                  "std": round(float(np.std(r2s)), 4)}}
    print(f"  [regression] {tag:<22} rho {out['spearman_rho']['mean']:+.4f}"
          f"  R2 {out['r2']['mean']:+.4f}")
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    af = pd.read_csv(PROC / "acoustic_features.csv")
    aa = pd.read_csv(PROC / "acoustic_features_all.csv").drop(
        columns=["tedlium_talk_id"], errors="ignore")

    base = d[["talk_id", "speaker", "engagement_label",
              "engagement_score_debiased"]]
    m = base.merge(tf, on="talk_id").merge(af, on="talk_id")
    m_all = base.merge(tf, on="talk_id").merge(aa, on="talk_id")
    tcols = [c for c in tf.columns if c != "talk_id"]
    acols = [c for c in af.columns if c != "talk_id"]
    aacols = [c for c in aa.columns if c != "talk_id"]
    m = m.dropna(subset=["engagement_label"]).reset_index(drop=True)
    m_all = m_all.dropna(subset=["engagement_label"]).reset_index(drop=True)

    print(f"talks with text + audio: {len(m)}")
    print(f"text features {len(tcols)}, screened acoustic {len(acols)}, "
          f"unscreened acoustic {len(aacols)}")

    y, g = m.engagement_label, m.speaker
    rep = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
           "n_talks": int(len(m)),
           "protocol": {"cv": f"speaker-disjoint StratifiedGroupKFold, "
                              f"{FOLDS} folds x {len(SEEDS)} seeds",
                        "estimates_per_model": FOLDS * len(SEEDS),
                        "metrics": ["accuracy", "f1_macro", "qwk", "mae"]},
           "n_text_features": len(tcols), "n_acoustic_screened": len(acols),
           "n_acoustic_unscreened": len(aacols)}

    rep["text_only"] = evaluate(m[tcols], y, g, "TEXT ONLY")
    rep["audio_only"] = evaluate(m[acols], y, g, "AUDIO ONLY (screened)")
    rep["fused"] = evaluate(m[tcols + acols], y, g, "FUSED (text + screened audio)")
    rep["audio_unscreened"] = evaluate(
        m_all[aacols], m_all.engagement_label, m_all.speaker,
        "AUDIO ONLY (UNSCREENED - leakage kept, for comparison)")

    print("\n=== regression on the continuous score ===")
    yc = m.engagement_score_debiased
    rep["regression"] = {
        "text_only": regress(m[tcols], yc, g, "text only"),
        "audio_only": regress(m[acols], yc, g, "audio only"),
        "fused": regress(m[tcols + acols], yc, g, "fused"),
    }

    # ---- significance ----
    def vals(cond):
        return np.array(rep[cond]["ensemble_soft_vote"]["accuracy"]["values"])
    t_, a_, f_ = vals("text_only"), vals("audio_only"), vals("fused")
    u_ = vals("audio_unscreened")
    sig = {}
    for nm, x, yv in [("fused_vs_text", t_, f_), ("fused_vs_audio", a_, f_),
                      ("text_vs_audio", a_, t_),
                      ("unscreened_vs_screened_audio", a_, u_)]:
        st, p = ttest_rel(yv, x)
        sig[nm] = {"diff_pp": round(float((yv.mean() - x.mean()) * 100), 2),
                   "t": round(float(st), 3), "p": round(float(p), 5),
                   "significant_at_0.05": bool(p < 0.05)}
    rep["significance"] = sig

    print("\n" + "=" * 64)
    print("MODALITY ABLATION (ensemble soft-vote, 20 estimates)")
    print("=" * 64)
    for c, lbl in [("text_only", "text only"), ("audio_only", "audio only"),
                   ("fused", "fused"),
                   ("audio_unscreened", "audio, unscreened")]:
        r = rep[c]["ensemble_soft_vote"]
        print(f"  {lbl:<20} acc {r['accuracy']['mean']:.4f} "
              f"[{r['accuracy']['ci95'][0]:.4f},{r['accuracy']['ci95'][1]:.4f}]"
              f"  QWK {r['qwk']['mean']:+.4f}  MAE {r['mae']['mean']:.4f}")
    print("\n  paired tests:")
    for k, v in sig.items():
        print(f"    {k:<30} {v['diff_pp']:+6.2f} pp  p={v['p']:.5f}"
              f"{'  SIG' if v['significant_at_0.05'] else '  n.s.'}")

    (OUT / "modality_ablation.json").write_text(json.dumps(rep, indent=2))
    rows = []
    for cond in ("text_only", "audio_only", "fused", "audio_unscreened"):
        for mdl, r in rep[cond].items():
            rows.append({"condition": cond, "model": mdl,
                         "accuracy": r["accuracy"]["mean"],
                         "accuracy_std": r["accuracy"]["std"],
                         "qwk": r["qwk"]["mean"], "mae": r["mae"]["mean"],
                         "f1_macro": r["f1_macro"]["mean"]})
    pd.DataFrame(rows).to_csv(OUT / "modality_ablation.csv", index=False)
    print(f"\nwrote {(OUT / 'modality_ablation.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
