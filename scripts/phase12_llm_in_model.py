#!/usr/bin/env python3
"""Phase 12: does the LLM clarity score help the model, not just correlate?

Phase 4 measured LLM clarity's correlation with the label (rho 0.060 observed,
0.104 disattenuated, against 0.292 for classical readability). A weak marginal
correlation does not settle whether a feature helps *in combination* — a feature
can be individually weak and still add information the others lack.

So this tests it where it matters: added to the model, under the same protocol
as everything else. Three comparisons, on the 1,854 talks the LLM covered:

  text                     the baseline feature set
  text + LLM clarity       does it add?
  text + readability only  what the classical features it competes with give
  text - readability       does LLM clarity SUBSTITUTE for them?

The substitution test is the interesting one. If LLM clarity can replace six
classical readability measures, that is a finding even if it does not improve on
them.

Run:  python scripts/phase12_llm_in_model.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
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
OUT = ROOT / "outputs" / "phase12"
SEEDS = [42, 43]
FOLDS = 5
ORD = {"Low": 0, "Medium": 1, "High": 2}
READ = ["read_flesch_ease", "read_flesch_kincaid", "read_gunning_fog",
        "read_smog", "read_ari", "read_pct_difficult_words"]
LLM = ["llm_clarity_mean", "llm_structure_mean"]


def run(X, y, g, tag):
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
    r = {"n_features": X.shape[1],
         "accuracy": round(float(np.mean(acc)), 4),
         "qwk": round(float(np.mean(qwk)), 4), "_qwk": qwk}
    print(f"  {tag:<30} feats={X.shape[1]:>3}  acc {r['accuracy']:.4f}  "
          f"QWK {r['qwk']:+.4f}")
    return r


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    llm = pd.read_csv(PROC / "llm_clarity_features.csv")
    m = (d.merge(tf, on="talk_id").merge(llm, on="talk_id")
         .dropna(subset=["engagement_label"] + LLM).reset_index(drop=True))
    tcols = [c for c in tf.columns if c != "talk_id"]
    no_read = [c for c in tcols if c not in READ]
    y, g = m.engagement_label, m.speaker
    print(f"talks with an LLM score: {len(m)}  (median "
          f"{m.llm_n_runs.median():.0f} runs each)\n")

    res = {}
    res["text"] = run(m[tcols], y, g, "text (baseline)")
    res["text_plus_llm"] = run(m[tcols + LLM], y, g, "text + LLM clarity")
    res["text_minus_readability"] = run(m[no_read], y, g, "text - readability")
    res["llm_replaces_readability"] = run(m[no_read + LLM], y, g,
                                          "text - readability + LLM")
    res["llm_alone"] = run(m[LLM], y, g, "LLM clarity alone")
    res["readability_alone"] = run(m[READ], y, g, "readability alone")

    tests = {}
    for nm, a, b in [("llm_adds_to_text", "text", "text_plus_llm"),
                     ("llm_substitutes_for_readability",
                      "text_minus_readability", "llm_replaces_readability"),
                     ("llm_vs_readability_alone",
                      "readability_alone", "llm_alone")]:
        t, p = ttest_rel(res[b]["_qwk"], res[a]["_qwk"])
        tests[nm] = {"qwk_diff": round(res[b]["qwk"] - res[a]["qwk"], 4),
                     "p": round(float(p), 5), "significant": bool(p < 0.05)}
        print(f"\n  {nm:<34} dQWK {tests[nm]['qwk_diff']:+.4f}  "
              f"p={tests[nm]['p']:.5f}"
              f"{'  SIGNIFICANT' if tests[nm]['significant'] else '  n.s.'}")

    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
             for k, v in res.items()}
    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "n_talks": int(len(m)),
               "median_llm_runs_per_talk": float(m.llm_n_runs.median()),
               "protocol": f"speaker-disjoint, {FOLDS} folds x {len(SEEDS)} seeds, SVC(rbf)",
               "results": clean, "tests": tests,
               "caveat": ("The LLM feature is a median of one run per talk, "
                          "reliability 0.335 by Spearman-Brown from the 15-run "
                          "study. A null result here is partly a statement "
                          "about that measurement, not only about the feature.")}
    (OUT / "llm_in_model.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {(OUT/'llm_in_model.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
