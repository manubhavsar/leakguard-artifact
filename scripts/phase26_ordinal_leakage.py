#!/usr/bin/env python3
"""Phase 26: does the leakage audit survive a fourth model family?

Every leakage price in this paper was measured with linear models, forests,
boosting and an ensemble of those. A fair objection is that the 38.25-point
figure is a fact about that particular set of classifiers rather than about
the label -- and the model-family spread detector makes the objection sharper,
since it is *built* on families disagreeing under a circular label.

An ordinal-native model is a genuinely different inductive bias: it predicts
through K-1 cumulative thresholds rather than a K-way decision boundary. If
the circular label fools it by a similar margin, the leakage finding is a
property of the target, not of classifier choice. If it does not, the audit
needs qualifying.

Runs the honest and circular conditions from phase 3 with the ordinal logit
added, on identical features and folds.

Run:  python scripts/phase26_ordinal_leakage.py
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
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.miscmodels.ordinal_model import OrderedModel

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase26"

ORDER = ["Low", "Medium", "High"]
ORD = {k: i for i, k in enumerate(ORDER)}
SEEDS = [42, 43]
FOLDS = 5
N_COMP = 60
# the recipe the withdrawn prototype used, reconstructed from its README
V1 = ["lex_ttr", "read_flesch_ease", "sent_swing_mean_abs",
      "pace_words_per_sec", "rhet_question_per100sent"]


def ordinal_logit(Xtr, ytr, Xte):
    try:
        res = OrderedModel(ytr, Xtr, distr="logit").fit(
            method="lbfgs", maxiter=400, disp=False)
        return np.asarray(res.model.predict(res.params, exog=Xte)).argmax(axis=1)
    except Exception:                                       # noqa: BLE001
        return np.full(len(Xte), 1)


def run_condition(X, yo, groups, tag) -> dict:
    fams = {
        "linear": lambda a, b, c: LogisticRegression(
            max_iter=3000, random_state=0).fit(a, b).predict(c),
        "forest": lambda a, b, c: RandomForestClassifier(
            n_estimators=300, random_state=0, n_jobs=-1).fit(a, b).predict(c),
        "boosting": lambda a, b, c: HistGradientBoostingClassifier(
            random_state=0).fit(a, b).predict(c),
        "ordinal": ordinal_logit,
    }
    out = {k: {"acc": [], "qwk": []} for k in fams}
    ystr = pd.Series(yo).map({v: k for k, v in ORD.items()})
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, ystr, groups):
            imp = SimpleImputer(strategy="median").fit(X.iloc[tr])
            sc = StandardScaler().fit(imp.transform(X.iloc[tr]))
            A = sc.transform(imp.transform(X.iloc[tr]))
            B = sc.transform(imp.transform(X.iloc[te]))
            pca = PCA(n_components=min(N_COMP, A.shape[1]),
                      random_state=seed).fit(A)
            Ap, Bp = pca.transform(A), pca.transform(B)
            for name, fn in fams.items():
                a, b = (Ap, Bp) if name == "ordinal" else (A, B)
                p = np.asarray(fn(a, yo[tr], b))
                out[name]["acc"].append(accuracy_score(yo[te], p))
                out[name]["qwk"].append(
                    cohen_kappa_score(yo[te], p, weights="quadratic"))
    print(f"\n  {tag}")
    for name, r in out.items():
        print(f"    {name:<10} acc {np.mean(r['acc']):.4f}  "
              f"QWK {np.mean(r['qwk']):+.4f}")
    return {k: {"acc_mean": round(float(np.mean(v["acc"])), 4),
                "qwk_mean": round(float(np.mean(v["qwk"])), 4),
                "acc_values": [round(float(x), 4) for x in v["acc"]]}
            for k, v in out.items()}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    m = (d[["talk_id", "speaker", "engagement_label"]].merge(tf, on="talk_id")
         .dropna(subset=["engagement_label"]).reset_index(drop=True))
    cols = [c for c in tf.columns if c != "talk_id"]
    X, groups = m[cols], m["speaker"]

    y_honest = m["engagement_label"].map(ORD).to_numpy()

    present = [c for c in V1 if c in X.columns]
    z = (X[present] - X[present].mean()) / X[present].std()
    s = z.sum(axis=1)
    q = np.quantile(s, [1 / 3, 2 / 3])
    y_circ = np.digitize(s, q)

    print(f"talks {len(m)}  features {len(cols)}  circular recipe: {present}")
    honest = run_condition(X, y_honest, groups, "A. HONEST label")
    circ = run_condition(X, y_circ, groups, "C. CIRCULAR label")

    print("\n" + "=" * 62)
    print("  inflation from the circular label, by model family")
    infl = {}
    for name in honest:
        gap = circ[name]["acc_mean"] - honest[name]["acc_mean"]
        infl[name] = round(float(gap) * 100, 2)
        print(f"    {name:<10} {honest[name]['acc_mean']:.4f} -> "
              f"{circ[name]['acc_mean']:.4f}   {gap*100:+.2f} pp")

    flex = max(circ["forest"]["acc_mean"], circ["boosting"]["acc_mean"])
    spread_c = circ["linear"]["acc_mean"] - flex
    flex_h = max(honest["forest"]["acc_mean"], honest["boosting"]["acc_mean"])
    spread_h = honest["linear"]["acc_mean"] - flex_h
    print(f"\n  model-family spread   honest {spread_h:+.4f}   "
          f"circular {spread_c:+.4f}")

    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "n_talks": int(len(m)), "circular_recipe": present,
               "protocol": f"speaker-disjoint, {FOLDS} folds x {len(SEEDS)} seeds",
               "honest": honest, "circular": circ,
               "inflation_pp_by_family": infl,
               "family_spread": {"honest": round(float(spread_h), 4),
                                 "circular": round(float(spread_c), 4)}}
    (OUT / "ordinal_leakage.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {(OUT / 'ordinal_leakage.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
