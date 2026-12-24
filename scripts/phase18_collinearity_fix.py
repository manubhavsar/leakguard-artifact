#!/usr/bin/env python3
"""Phase 18: locate and remove the residual multicollinearity, properly.

The paper reported a condition number of 6.5e16 after collapsing the
readability block, and attributed the remainder to the 20-point sentiment
contour. That attribution was a guess, and it was wrong: the contour points
are barely correlated with one another (max pairwise |r| = 0.14).

An SVD says what the guess could not. The smallest singular value is exactly
zero -- not small, zero -- so the matrix is not merely ill-conditioned but
rank-deficient, and the null-space direction loads on exactly three features:
sent_pos_ratio, sent_neg_ratio, sent_neutral_ratio. They are proportions of
one whole and sum to 1.000000 for every talk. Any one is a deterministic
function of the other two.

The fix is the standard treatment for compositional data: drop one as a
reference category. This is not a modelling choice with a tradeoff to weigh --
the dropped column carries no information the other two lack.

Reports the condition number before/after and the accuracy cost, so the claim
that it is free is measured rather than asserted.

Run:  python scripts/phase18_collinearity_fix.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase18"

SEEDS = [42, 43, 44, 45]
FOLDS = 5
ORD = {"Low": 0, "Medium": 1, "High": 2}
COMPOSITIONAL = ["sent_pos_ratio", "sent_neg_ratio", "sent_neutral_ratio"]
DROP = "sent_neutral_ratio"          # reference category; the choice is arbitrary


def cond(X: pd.DataFrame) -> float:
    Z = StandardScaler().fit_transform(X.dropna())
    return float(np.linalg.cond(Z))


def evaluate(X, y, groups) -> tuple[list[float], list[float]]:
    yo = y.map(ORD).to_numpy()
    accs, qwks = [], []
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            m = Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler()),
                          ("clf", SVC(random_state=seed))])
            m.fit(X.iloc[tr], y.iloc[tr])
            pred = m.predict(X.iloc[te])
            accs.append(accuracy_score(y.iloc[te], pred))
            qwks.append(cohen_kappa_score(yo[te], pd.Series(pred).map(ORD).to_numpy(),
                                          weights="quadratic"))
    return accs, qwks


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ds = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    df = (ds[["talk_id", "speaker", "engagement_label"]].merge(tf, on="talk_id")
          .dropna(subset=["engagement_label"]).reset_index(drop=True))
    feats = [c for c in tf.columns if c != "talk_id"]
    X_all, y, g = df[feats], df["engagement_label"], df["speaker"]

    # ---- diagnosis ----
    s3 = df[COMPOSITIONAL].sum(axis=1)
    contour = [c for c in feats if "contour" in c]
    cc = df[contour].corr().abs().values.copy()
    np.fill_diagonal(cc, 0.0)
    print("diagnosis")
    print(f"  pos+neg+neutral: min {s3.min():.6f}  max {s3.max():.6f}")
    print(f"  contour points, max pairwise |r|: {cc.max():.3f} "
          f"(the paper's suspected cause -- it is not)")

    kept = [c for c in feats if c != DROP]
    c_before, c_after = cond(X_all), cond(df[kept])
    print(f"  condition number before {c_before:.3g}  after {c_after:.3g}")

    # ---- cost ----
    a0, q0 = evaluate(X_all, y, g)
    a1, q1 = evaluate(df[kept], y, g)
    d_acc = float(np.mean(a1) - np.mean(a0))
    d_qwk = float(np.mean(q1) - np.mean(q0))
    p_acc = float(ttest_rel(a1, a0).pvalue)
    p_qwk = float(ttest_rel(q1, q0).pvalue)

    print("\ncost of dropping the redundant column")
    print(f"  accuracy {np.mean(a0):.4f} -> {np.mean(a1):.4f} "
          f"({d_acc:+.4f}, p={p_acc:.4f})")
    print(f"  QWK      {np.mean(q0):.4f} -> {np.mean(q1):.4f} "
          f"({d_qwk:+.4f}, p={p_qwk:.4f})")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_talks": int(len(df)),
        "diagnosis": {
            "compositional_features": COMPOSITIONAL,
            "row_sum_min": round(float(s3.min()), 6),
            "row_sum_max": round(float(s3.max()), 6),
            "contour_max_pairwise_abs_r": round(float(cc.max()), 4),
            "paper_previous_attribution": "20-point sentiment contour",
            "actual_cause": ("three sentiment proportions summing to 1, an "
                             "exact linear dependency"),
        },
        "dropped": DROP,
        "condition_number_before": c_before,
        "condition_number_after": c_after,
        "accuracy_before": round(float(np.mean(a0)), 4),
        "accuracy_after": round(float(np.mean(a1)), 4),
        "accuracy_delta": round(d_acc, 4), "accuracy_p": round(p_acc, 4),
        "qwk_before": round(float(np.mean(q0)), 4),
        "qwk_after": round(float(np.mean(q1)), 4),
        "qwk_delta": round(d_qwk, 4), "qwk_p": round(p_qwk, 4),
    }
    (OUT / "collinearity_fix.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {(OUT / 'collinearity_fix.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
