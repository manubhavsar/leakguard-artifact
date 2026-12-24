#!/usr/bin/env python3
"""Phase 6: TF-IDF + SVD, and the question it raises.

TF-IDF over transcripts is standard in this literature, but it mostly encodes
TOPIC. If accuracy jumps when we add it, the model may be learning "talks about
space rate higher" rather than anything about delivery — which would quietly
undermine a paper titled *speech and linguistic analysis*.

So this does three things rather than one:

  1. TF-IDF -> TruncatedSVD, fitted INSIDE each fold. Fitting the vectoriser on
     all data before splitting would leak test-set vocabulary statistics into
     training, which is a subtle and very common error.
  2. An explicit with/without-TF-IDF ablation, so its contribution is measured
     rather than assumed.
  3. A topic-confound test: train on TED's own topic tags and see how well the
     same TF-IDF representation predicts TOPIC. If it predicts topic far better
     than engagement, we know what it is really carrying.

Dimensionality is justified against sample size rather than picked by habit:
1,852 talks against k components is a k:1 ratio, reported in the output.

Run:  python scripts/phase6_tfidf_svd.py
"""
from __future__ import annotations

import ast
import json
import pathlib
import re
import sys
import warnings
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase6"
SEEDS = [42, 43]
FOLDS = 5
ORD = {"Low": 0, "Medium": 1, "High": 2}
PAREN = re.compile(r"\([^)]*\)")


def text_pipeline(k: int):
    """TF-IDF then SVD, both fitted per fold."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2),
                                  min_df=3, sublinear_tf=True,
                                  stop_words="english")),
        ("svd", TruncatedSVD(n_components=k, random_state=42)),
    ])


def evaluate(build_X, y, groups, tag, texts=None):
    yo = y.map(ORD).to_numpy()
    acc, qwk = [], []
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(np.zeros(len(y)), y, groups):
            Xtr, Xte = build_X(tr, te, seed)
            m = HistGradientBoostingClassifier(random_state=seed)
            m.fit(Xtr, y.iloc[tr])
            p = m.predict(Xte)
            po = pd.Series(p).map(ORD).to_numpy()
            acc.append(accuracy_score(y.iloc[te], p))
            qwk.append(cohen_kappa_score(yo[te], po, weights="quadratic"))
    r = {"accuracy": round(float(np.mean(acc)), 4),
         "acc_std": round(float(np.std(acc)), 4),
         "qwk": round(float(np.mean(qwk)), 4),
         "_acc": acc, "_qwk": qwk}
    print(f"  {tag:<28} acc {r['accuracy']:.4f}+/-{r['acc_std']:.4f}  "
          f"QWK {r['qwk']:+.4f}")
    return r


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    m = d.merge(tf, on="talk_id").dropna(subset=["engagement_label"])
    m = m.reset_index(drop=True)
    m["clean"] = (m.transcript.fillna("").map(lambda t: PAREN.sub(" ", str(t)))
                  .str.replace(r"\s+", " ", regex=True).str.strip())
    tcols = [c for c in tf.columns if c != "talk_id"]
    y, groups, texts = m.engagement_label, m.speaker, m.clean
    print(f"talks {len(m)}   handcrafted text features {len(tcols)}")

    dense = m[tcols].to_numpy()
    imp_sc = Pipeline([("imp", SimpleImputer(strategy="median")),
                       ("sc", StandardScaler())])
    res = {}

    def build_dense(tr, te, seed):
        p = imp_sc.fit(dense[tr])
        return p.transform(dense[tr]), p.transform(dense[te])
    res["handcrafted_only"] = evaluate(build_dense, y, groups, "handcrafted only")

    for k in (100, 200, 300):
        def build_tfidf(tr, te, seed, k=k):
            tp = text_pipeline(k).fit(texts.iloc[tr])
            return tp.transform(texts.iloc[tr]), tp.transform(texts.iloc[te])
        res[f"tfidf_svd{k}_only"] = evaluate(
            build_tfidf, y, groups, f"tfidf+svd{k} only")

        def build_both(tr, te, seed, k=k):
            tp = text_pipeline(k).fit(texts.iloc[tr])
            p = imp_sc.fit(dense[tr])
            return (np.hstack([p.transform(dense[tr]), tp.transform(texts.iloc[tr])]),
                    np.hstack([p.transform(dense[te]), tp.transform(texts.iloc[te])]))
        res[f"handcrafted_plus_tfidf{k}"] = evaluate(
            build_both, y, groups, f"handcrafted + tfidf{k}")

    # ---------- the topic-confound test ----------
    print("\n--- does TF-IDF predict TOPIC better than engagement? ---")
    tags = m.tags.map(lambda s: [t.strip().lower() for t in ast.literal_eval(s)]) \
        if "tags" in m else None
    topic_res = None
    if tags is None:
        raw = pd.read_csv(PROC.parent / "raw" / "ted_main.csv")
        raw["tid"] = raw.url.str.strip().str.rstrip("/").str.rsplit("/", n=1).str[-1]
        mm = m.merge(raw[["tid", "tags"]], left_on="talk_id", right_on="tid",
                     how="left")
        tags = mm.tags.fillna("[]").map(
            lambda s: [t.strip().lower() for t in ast.literal_eval(s)])
    common = [t for t, _ in Counter(t for ts in tags for t in ts).most_common(1)]
    if common:
        top = common[0]
        ytopic = pd.Series([top in ts for ts in tags]).map(
            {True: "High", False: "Low"})
        keep = ytopic.notna()
        print(f"  target: has tag '{top}'  ({(ytopic=='High').sum()} of {len(ytopic)})")

        def build_tfidf_topic(tr, te, seed):
            tp = text_pipeline(200).fit(texts.iloc[tr])
            return tp.transform(texts.iloc[tr]), tp.transform(texts.iloc[te])
        topic_res = evaluate(build_tfidf_topic, ytopic, groups,
                             f"tfidf200 -> predict tag '{top}'")

    from scipy.stats import ttest_rel
    best_tf = max((k for k in res if k.startswith("handcrafted_plus")),
                  key=lambda k: res[k]["qwk"])
    t, p = ttest_rel(res[best_tf]["_qwk"], res["handcrafted_only"]["_qwk"])
    verdict = {"best_tfidf_config": best_tf,
               "qwk_gain": round(res[best_tf]["qwk"] - res["handcrafted_only"]["qwk"], 4),
               "p": round(float(p), 5), "significant": bool(p < 0.05)}
    print(f"\n  best TF-IDF config: {best_tf}")
    print(f"  QWK gain over handcrafted alone: {verdict['qwk_gain']:+.4f}  "
          f"p={verdict['p']:.5f}{'  SIG' if verdict['significant'] else '  n.s.'}")

    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
             for k, v in res.items()}
    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "n_talks": int(len(m)),
               "samples_per_component": {str(k): round(len(m) / k, 1)
                                         for k in (100, 200, 300)},
               "results": clean, "verdict": verdict,
               "topic_confound_test": ({k: v for k, v in topic_res.items()
                                        if not k.startswith("_")}
                                       if topic_res else None)}
    (OUT / "tfidf_svd.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {(OUT/'tfidf_svd.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
