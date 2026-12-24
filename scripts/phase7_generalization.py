#!/usr/bin/env python3
"""Phase 7: generalisation splits and label-definition sensitivity.

Four questions a reviewer will ask, answered in one place.

  1. TOPIC-HELD-OUT. TF-IDF gave the largest single accuracy gain on the
     three-class task (+0.088 QWK, p=0.0002), but the confound test showed the
     same representation predicts TED's 'technology' tag at 0.80 accuracy versus
     0.50 for engagement. So: train on some topics, test on talks whose dominant
     topic was never seen. If performance survives, the model is not simply doing
     topic classification.

  2. TEMPORAL. Train on older talks, test on newer. The label is stationary
     across years (rho -0.032, docs/AUDIT.md), so a drop here means the LANGUAGE
     of engagement shifted, not the target.

  3. TEDx vs curated. Kept as a robustness check, NOT as out-of-distribution
     validation -- docs/AUDIT.md found TEDx talks on TED.com are editor-curated
     and match the rest of the corpus on score, views, duration and length.

  4. LABEL SENSITIVITY. Four label variants exist from phase 1. If results swing
     wildly across them, the headline depends on a construction choice that
     papers usually state in one sentence. That is worth knowing either way, and
     it is the third contribution in docs/DECISIONS.md.

Run:  python scripts/phase7_generalization.py
"""
from __future__ import annotations

import ast
import json
import pathlib
import sys
import warnings
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs" / "phase7"
ORD = {"Low": 0, "Medium": 1, "High": 2}
SEEDS = [42, 43]
FOLDS = 5


def model():
    # SVM-RBF at defaults is the best configuration found in phase 6 tuning
    return Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("sc", StandardScaler()), ("clf", SVC(random_state=42))])


def score(ytrue, ypred):
    yo = pd.Series(ytrue).map(ORD).to_numpy()
    po = pd.Series(ypred).map(ORD).to_numpy()
    return (accuracy_score(ytrue, ypred),
            cohen_kappa_score(yo, po, weights="quadratic"))


def cv_baseline(X, y, g, tag):
    acc, qwk = [], []
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, g):
            m = model().fit(X.iloc[tr], y.iloc[tr])
            a, q = score(y.iloc[te], m.predict(X.iloc[te]))
            acc.append(a); qwk.append(q)
    r = {"accuracy": round(float(np.mean(acc)), 4),
         "qwk": round(float(np.mean(qwk)), 4)}
    print(f"  {tag:<34} acc {r['accuracy']:.4f}  QWK {r['qwk']:+.4f}")
    return r


def holdout(X, y, mask_test, tag):
    """Train on ~mask_test, evaluate on mask_test. A genuine held-out split."""
    tr, te = ~mask_test, mask_test
    if te.sum() < 50 or tr.sum() < 200:
        print(f"  {tag:<34} SKIPPED (test {te.sum()}, train {tr.sum()})")
        return None
    m = model().fit(X[tr], y[tr])
    a, q = score(y[te], m.predict(X[te]))
    r = {"accuracy": round(float(a), 4), "qwk": round(float(q), 4),
         "n_train": int(tr.sum()), "n_test": int(te.sum())}
    print(f"  {tag:<34} acc {a:.4f}  QWK {q:+.4f}   "
          f"(train {r['n_train']}, test {r['n_test']})")
    return r


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    m = d.merge(tf, on="talk_id")
    em = PROC / "text_embeddings.csv"
    cols = [c for c in tf.columns if c != "talk_id"]
    if em.exists():
        e = pd.read_csv(em)
        m = m.merge(e, on="talk_id")
        cols += [c for c in e.columns if c != "talk_id"]
    m = m.dropna(subset=["engagement_label"]).reset_index(drop=True)
    X, y, g = m[cols], m.engagement_label, m.speaker
    print(f"talks {len(m)}   features {len(cols)}   (text + embeddings)\n")

    rep = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
           "n_talks": int(len(m)), "n_features": len(cols),
           "model": "SVC(rbf) defaults - best config from phase 6"}

    print("--- reference: speaker-disjoint CV ---")
    rep["reference_cv"] = cv_baseline(X, y, g, "speaker-disjoint CV")
    base_q = rep["reference_cv"]["qwk"]

    # ---------- topic-held-out ----------
    print("\n--- 1. topic-held-out (does it survive unseen topics?) ---")
    raw = pd.read_csv(RAW / "ted_main.csv")
    raw["tid"] = raw.url.str.strip().str.rstrip("/").str.rsplit("/", n=1).str[-1]
    mm = m.merge(raw[["tid", "tags"]], left_on="talk_id", right_on="tid", how="left")
    tags = mm.tags.fillna("[]").map(
        lambda s: [t.strip().lower() for t in ast.literal_eval(s)])
    freq = Counter(t for ts in tags for t in ts)
    topic_res = {}
    for topic, _ in freq.most_common(4):
        mask = np.array([topic in ts for ts in tags])
        topic_res[topic] = holdout(X, y, mask, f"hold out '{topic}'")
    rep["topic_holdout"] = topic_res

    # ---------- temporal ----------
    print("\n--- 2. temporal (train older, test newer) ---")
    yr = pd.to_datetime(m.publish_date).dt.year
    temporal = {}
    for cut in (2013, 2014, 2015):
        temporal[str(cut)] = holdout(X, y, (yr >= cut).to_numpy(),
                                     f"train <{cut}, test >={cut}")
    rep["temporal_holdout"] = temporal

    # ---------- TEDx ----------
    print("\n--- 3. TEDx held out (robustness, NOT out-of-distribution) ---")
    ev = mm.get("event")
    if ev is None:
        mm2 = m.merge(raw[["tid", "event"]], left_on="talk_id", right_on="tid",
                      how="left")
        ev = mm2.event
    rep["tedx_holdout"] = holdout(
        X, y, ev.astype(str).str.startswith("TEDx").to_numpy(), "hold out TEDx")

    # ---------- label sensitivity ----------
    print("\n--- 4. label-definition sensitivity ---")
    variants = {
        "primary_debiased": m.engagement_score_debiased,
        "raw_composite_no_debias": m.raw_composite_score,
        "debiased_plus_log_views": m.engagement_score_debiased_inclviews,
        "composite_incl_informative": m.composite_incl_informative,
    }
    sens = {}
    for name, s in variants.items():
        if s.isna().all():
            continue
        lo, hi = np.quantile(s.dropna(), [1 / 3, 2 / 3])
        yv = pd.cut(s, [-np.inf, lo, hi, np.inf],
                    labels=["Low", "Medium", "High"]).astype(str)
        keep = yv != "nan"
        sens[name] = cv_baseline(X[keep.to_numpy()], yv[keep], g[keep], name)
        sens[name]["agreement_with_primary_pct"] = round(
            100 * float((yv == m.engagement_label.astype(str)).mean()), 2)
    rep["label_sensitivity"] = sens
    spread = max(v["qwk"] for v in sens.values()) - min(v["qwk"] for v in sens.values())
    rep["label_sensitivity_qwk_spread"] = round(float(spread), 4)
    print(f"\n  QWK spread across label variants: {spread:.4f}")

    (OUT / "generalization.json").write_text(json.dumps(rep, indent=2))
    print("\n" + "=" * 60)
    print("SUMMARY vs speaker-disjoint CV baseline "
          f"(QWK {base_q:+.4f})")
    print("=" * 60)
    for k, v in list(topic_res.items()):
        if v:
            print(f"  topic held out '{k}':{'':<10} QWK {v['qwk']:+.4f} "
                  f"({v['qwk']-base_q:+.4f})")
    for k, v in temporal.items():
        if v:
            print(f"  temporal >={k}:{'':<17} QWK {v['qwk']:+.4f} "
                  f"({v['qwk']-base_q:+.4f})")
    if rep["tedx_holdout"]:
        print(f"  TEDx held out:{'':<20} QWK {rep['tedx_holdout']['qwk']:+.4f} "
              f"({rep['tedx_holdout']['qwk']-base_q:+.4f})")
    print(f"\nwrote {(OUT/'generalization.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
