#!/usr/bin/env python3
"""Phase 3: the leakage audit -- what inflated accuracy actually buys you.

Three conditions, identical features, identical models, identical folds. Only the
integrity of the setup changes.

  A. HONEST
     70 linguistic features (audience-reaction markers stripped) predicting the
     external, debiased viewer-rating label. This is the defensible number.

  B. REACTION-MARKER LEAKAGE
     Same, plus counts of "(Laughter)" / "(Applause)" from the transcript. Those
     markers ARE the audience response, transcribed into the input. Any TED work
     that featurises raw transcript text inherits this silently.

  C. CIRCULAR LABEL
     The label is rebuilt the way this project's withdrawn v1 built it -- a
     formula over lexical diversity, readability, sentiment swings, pacing and
     question density -- and the model is then trained on features that include
     those same quantities. The label is a function of the input.

The gap between A and C is the headline: it prices the methodological error that
sank v1, on the same data, with everything else held constant.

Protocol: stratified 5-fold CV, mean +/- std. Scaling happens INSIDE each fold
via a Pipeline, so no preprocessing statistic crosses the fold boundary.

Run:  python scripts/phase3_leakage_audit.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (StratifiedGroupKFold, StratifiedKFold,
                                     cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase3"

SEED = 42
FOLDS = 5
# Repeated CV. The first version used 5 folds and could not detect the
# reaction-marker effect: +2.59 pp came out at p=0.122. 5 folds x 4 seeds = 20
# estimates gives the power to say whether that effect is real.
SEEDS = [42, 43, 44, 45]
SCORING = ["accuracy", "f1_macro"]
ORD = {"Low": 0, "Medium": 1, "High": 2}

# The feature set v1 described using, reconstructed from its README:
# "Lexical Diversity, Flesch Reading Ease, Sentiment Swings, Pacing, Question
#  Density". These are the ingredients of the circular label in condition C.
V1_INGREDIENTS = ["lex_ttr", "read_flesch_ease", "sent_swing_mean_abs",
                  "pace_words_per_sec", "rhet_question_per100sent"]


def models() -> dict:
    def pipe(clf):
        return Pipeline([("scale", StandardScaler()), ("clf", clf)])
    base = {
        "logistic_regression": pipe(LogisticRegression(max_iter=2000,
                                                       random_state=SEED)),
        # SVC(probability=True) is deprecated in sklearn 1.9; calibrate instead
        # so the soft-voting ensemble still gets predict_proba.
        "svm_rbf": pipe(CalibratedClassifierCV(SVC(random_state=SEED),
                                               ensemble=False)),
        "random_forest": pipe(RandomForestClassifier(n_estimators=400,
                                                     random_state=SEED,
                                                     n_jobs=-1)),
        "extra_trees": pipe(ExtraTreesClassifier(n_estimators=400,
                                                 random_state=SEED, n_jobs=-1)),
        "hist_gradient_boosting": pipe(
            HistGradientBoostingClassifier(random_state=SEED)),
    }
    base["ensemble_soft_vote"] = VotingClassifier(
        estimators=[(k, v) for k, v in base.items()], voting="soft", n_jobs=-1)
    return base


def evaluate(X: pd.DataFrame, y: pd.Series, tag: str,
             groups: pd.Series | None = None) -> dict:
    """Repeated CV over SEEDS. groups=speaker -> speaker-disjoint folds, without
    which a speaker with several talks sits in train and test at once."""
    from sklearn.metrics import cohen_kappa_score, mean_absolute_error
    yo = y.map(ORD).to_numpy()
    res = {}
    print(f"\n=== {tag} ===")
    print(f"  n={len(X)}  features={X.shape[1]}  "
          f"classes={dict(y.value_counts().sort_index())}")
    majority = float(y.value_counts(normalize=True).max())
    res["_majority_class_baseline_accuracy"] = round(majority, 4)
    print(f"  majority-class baseline accuracy: {majority:.4f}")
    for name in models():
        acc, f1s, qwk, mae = [], [], [], []
        for seed in SEEDS:
            if groups is not None:
                splits = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True,
                                              random_state=seed).split(X, y, groups)
            else:
                splits = StratifiedKFold(n_splits=FOLDS, shuffle=True,
                                         random_state=seed).split(X, y)
            mdl = models()[name]
            for tr, te in splits:
                mdl.fit(X.iloc[tr], y.iloc[tr])
                pred = mdl.predict(X.iloc[te])
                po = pd.Series(pred).map(ORD).to_numpy()
                acc.append(accuracy_score(y.iloc[te], pred))
                f1s.append(f1_score(y.iloc[te], pred, average="macro"))
                qwk.append(cohen_kappa_score(yo[te], po, weights="quadratic"))
                mae.append(mean_absolute_error(yo[te], po))
        res[name] = {
            "accuracy": {"mean": round(float(np.mean(acc)), 4),
                         "std": round(float(np.std(acc)), 4),
                         "ci95": [round(float(np.percentile(acc, 2.5)), 4),
                                  round(float(np.percentile(acc, 97.5)), 4)],
                         "folds": [round(float(v), 4) for v in acc]},
            "f1_macro": {"mean": round(float(np.mean(f1s)), 4),
                         "std": round(float(np.std(f1s)), 4)},
            "qwk": {"mean": round(float(np.mean(qwk)), 4),
                    "std": round(float(np.std(qwk)), 4)},
            "mae": {"mean": round(float(np.mean(mae)), 4),
                    "std": round(float(np.std(mae)), 4)},
        }
        r = res[name]
        print(f"  {name:<24} acc {r['accuracy']['mean']:.4f}"
              f"+/-{r['accuracy']['std']:.4f}  QWK {r['qwk']['mean']:+.4f}"
              f"  MAE {r['mae']['mean']:.4f}  F1 {r['f1_macro']['mean']:.4f}")
    return res


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ds = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    lf = pd.read_csv(PROC / "text_leakage_features.csv")
    for p in ("text_features.csv", "text_leakage_features.csv"):
        if not (PROC / p).exists():
            raise SystemExit(f"missing {p}; run phase3_extract_text_features.py")

    df = (ds[["talk_id", "speaker", "engagement_label", "tedlium_talk_id"]]
          .merge(tf, on="talk_id").merge(lf, on="talk_id"))
    feat_cols = [c for c in tf.columns if c != "talk_id"]
    leak_cols = [c for c in lf.columns if c != "talk_id"]
    df = df.dropna(subset=feat_cols + ["engagement_label"]).reset_index(drop=True)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {"cv": f"stratified {FOLDS}-fold", "seed": SEED,
                     "scaling": "StandardScaler inside each fold via Pipeline",
                     "metrics": SCORING},
        "n_talks": int(len(df)),
        "n_linguistic_features": len(feat_cols),
        "n_leakage_features": len(leak_cols),
    }

    y = df["engagement_label"]
    groups = df["speaker"]
    report["repeat_speakers"] = {
        "distinct_speakers": int(groups.nunique()),
        "talks_by_repeat_speakers": int(
            groups.map(groups.value_counts()).gt(1).sum()),
        "note": ("speaker-disjoint folds are the honest protocol; without them a "
                 "speaker with several talks sits in train and test at once"),
    }

    # ---- A. honest, speaker-disjoint folds (the reportable protocol) ----
    report["A_honest"] = evaluate(
        df[feat_cols], y,
        "A. HONEST -- linguistic features -> external label (speaker-disjoint)",
        groups=groups)

    # ---- A2. same thing with speakers allowed to straddle folds ----
    report["A2_speaker_leakage"] = evaluate(
        df[feat_cols], y,
        "A2. SPEAKER LEAKAGE -- identical setup, speakers NOT held out")

    # ---- B. reaction-marker leakage ----
    report["B_reaction_marker_leakage"] = evaluate(
        df[feat_cols + leak_cols], y,
        "B. LEAKY FEATURES -- + transcribed (Laughter)/(Applause)",
        groups=groups)

    # ---- C. circular label ----
    z = (df[V1_INGREDIENTS] - df[V1_INGREDIENTS].mean()) / df[V1_INGREDIENTS].std()
    circ = z.sum(axis=1)
    lo, hi = np.quantile(circ, [1 / 3, 2 / 3])
    y_circ = pd.cut(circ, [-np.inf, lo, hi, np.inf],
                    labels=["Low", "Medium", "High"])
    report["C_circular_label"] = evaluate(
        df[feat_cols], y_circ,
        "C. CIRCULAR LABEL -- label computed from the model's own features",
        groups=groups)
    report["C_circular_label"]["_label_recipe"] = {
        "ingredients": V1_INGREDIENTS,
        "method": "z-score each, sum, tertile-bin",
        "note": ("reconstructs the withdrawn v1 approach: the target is a "
                 "deterministic function of five features the model also reads"),
        "agreement_with_external_label_pct": round(
            100.0 * float((y_circ.astype(str) == y.astype(str)).mean()), 2),
    }

    # ---- D. binary High vs Low, for comparability with prior work ----
    # Tanveer et al. (arXiv:1906.03940) report AUC 0.83 on binary median splits
    # of individual rating categories using text + prosody. Our three-class task
    # is not comparable to that, so we also run the nearest comparable setup:
    # High vs Low with Medium dropped, scored by ROC AUC. Still text-only here,
    # so this is a partial comparison, not a like-for-like one.
    bin_mask = df["engagement_label"].isin(["Low", "High"])
    Xb = df.loc[bin_mask, feat_cols]
    yb = (df.loc[bin_mask, "engagement_label"] == "High").astype(int)
    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    print("\n=== D. BINARY High-vs-Low (text only) -- for positioning ===")
    print(f"  n={len(Xb)}  features={Xb.shape[1]}")
    dres = {}
    for name, mdl in models().items():
        cvr = cross_validate(mdl, Xb, yb, cv=cv, scoring=["roc_auc", "accuracy"],
                             n_jobs=1)
        dres[name] = {
            "roc_auc": {"mean": round(float(cvr["test_roc_auc"].mean()), 4),
                        "std": round(float(cvr["test_roc_auc"].std()), 4)},
            "accuracy": {"mean": round(float(cvr["test_accuracy"].mean()), 4),
                         "std": round(float(cvr["test_accuracy"].std()), 4)}}
        print(f"  {name:<24} auc {dres[name]['roc_auc']['mean']:.4f} "
              f"+/- {dres[name]['roc_auc']['std']:.4f}   "
              f"acc {dres[name]['accuracy']['mean']:.4f}")
    dres["_note"] = ("text-only; prior work reporting AUC 0.83 used text + "
                     "prosody on per-category median splits, so this is a "
                     "positioning reference, not a like-for-like comparison")
    report["D_binary_high_vs_low"] = dres

    # ---- headline gaps ----
    def acc(cond):
        return report[cond]["ensemble_soft_vote"]["accuracy"]["mean"]

    report["headline"] = {
        "honest_accuracy": acc("A_honest"),
        "with_speaker_leakage": acc("A2_speaker_leakage"),
        "inflation_from_speaker_leakage_pp": round(
            100 * (acc("A2_speaker_leakage") - acc("A_honest")), 2),
        "with_reaction_markers": acc("B_reaction_marker_leakage"),
        "with_circular_label": acc("C_circular_label"),
        "inflation_from_reaction_markers_pp": round(
            100 * (acc("B_reaction_marker_leakage") - acc("A_honest")), 2),
        "inflation_from_circular_label_pp": round(
            100 * (acc("C_circular_label") - acc("A_honest")), 2),
        "metric": "ensemble soft-vote accuracy, stratified 5-fold mean",
    }

    from scipy.stats import ttest_rel
    def fv(c): return np.array(report[c]["ensemble_soft_vote"]["accuracy"]["folds"])
    sig = {}
    for nm, a, b in [("A2_speaker_leakage", "A_honest", "A2_speaker_leakage"),
                     ("B_reaction_markers", "A_honest", "B_reaction_marker_leakage"),
                     ("C_circular_label", "A_honest", "C_circular_label")]:
        st, p = ttest_rel(fv(b), fv(a))
        sig[nm] = {"diff_pp": round(float((fv(b).mean() - fv(a).mean()) * 100), 2),
                   "t": round(float(st), 3), "p": float(f"{p:.3e}"),
                   "significant_at_0.05": bool(p < 0.05),
                   "n_estimates": len(fv(a))}
    report["significance_vs_honest"] = sig
    print("\n--- significance vs condition A (paired over "
          f"{len(fv('A_honest'))} estimates) ---")
    for k, v in sig.items():
        print(f"  {k:<28} {v['diff_pp']:+6.2f} pp  p={v['p']:.3e}"
              f"{'  SIGNIFICANT' if v['significant_at_0.05'] else '  n.s.'}")

    (OUT / "leakage_audit.json").write_text(json.dumps(report, indent=2))

    rows = []
    for cond in ("A_honest", "A2_speaker_leakage", "B_reaction_marker_leakage",
                 "C_circular_label"):
        for m, r in report[cond].items():
            if m.startswith("_"):
                continue
            rows.append({"condition": cond, "model": m,
                         "accuracy_mean": r["accuracy"]["mean"],
                         "accuracy_std": r["accuracy"]["std"],
                         "f1_macro_mean": r["f1_macro"]["mean"],
                         "f1_macro_std": r["f1_macro"]["std"]})
    pd.DataFrame(rows).to_csv(OUT / "leakage_audit.csv", index=False)

    h = report["headline"]
    print("\n" + "=" * 62)
    print("HEADLINE (ensemble soft-vote, stratified 5-fold mean accuracy)")
    print("=" * 62)
    print(f"  A. honest (speaker-disjoint)     {h['honest_accuracy']:.4f}")
    print(f"  A2. speakers straddle folds      {h['with_speaker_leakage']:.4f}"
          f"   (+{h['inflation_from_speaker_leakage_pp']:.2f} pp)")
    print(f"  B. + reaction markers            {h['with_reaction_markers']:.4f}"
          f"   (+{h['inflation_from_reaction_markers_pp']:.2f} pp)")
    print(f"  C. circular label                {h['with_circular_label']:.4f}"
          f"   (+{h['inflation_from_circular_label_pp']:.2f} pp)")
    print(f"\n  circular label agrees with the real label on "
          f"{report['C_circular_label']['_label_recipe']['agreement_with_external_label_pct']}% "
          f"of talks")
    print(f"\nwrote {(OUT / 'leakage_audit.json').relative_to(ROOT)}")
    print(f"wrote {(OUT / 'leakage_audit.csv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
