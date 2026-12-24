#!/usr/bin/env python3
"""Phase 0, step 3: characterise the external label source.

Answers four questions with real numbers, all written to outputs/phase0/:

  1. How many talks survive the "is actually a talk" and minimum-ratings filters?
  2. Are raw rating counts confounded by popularity/age? Do proportions fix it?
     (This is the check that keeps the label honest; raw counts scale with views,
      proportions should not.)
  3. What do candidate engagement scores look like, and what class balance does a
     tertile split give?
  4. How many talks can be resolved to a speaker+year key, which is the upper
     bound on how many can later be joined to matched audio?

No label is derived from any feature this project computes. Every quantity here
comes from viewer rating counts and talk metadata only.

Run:  python scripts/phase0_characterize_labels.py
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
OUT = ROOT / "outputs" / "phase0"

RATING_COLS = [
    "beautiful", "funny", "ingenious", "ok", "fascinating", "persuasive",
    "inspiring", "longwinded", "informative", "jaw-dropping", "obnoxious",
    "confusing", "courageous", "unconvincing",
]

# Candidate engagement constructs. Each maps to (positive_cols, negative_cols).
# "informative" and "ok" are deliberately handled with care: "informative" is a
# content judgement rather than an engagement one, and "ok" is the lukewarm
# option, so it counts against engagement.
CANDIDATES = {
    "captivation_pos": (
        ["fascinating", "jaw-dropping", "inspiring", "funny", "beautiful",
         "courageous", "ingenious", "persuasive"],
        [],
    ),
    "disengagement_neg": (
        [], ["confusing", "longwinded", "unconvincing", "obnoxious", "ok"],
    ),
    "net_engagement": (
        ["fascinating", "jaw-dropping", "inspiring", "funny", "beautiful",
         "courageous", "ingenious", "persuasive"],
        ["confusing", "longwinded", "unconvincing", "obnoxious", "ok"],
    ),
    "fascinating_only": (["fascinating"], []),
}

MIN_RATINGS = 100  # a talk needs enough viewer annotations to be stable


def norm_title(s: str) -> str:
    s = str(s).lower()
    s = s.replace("’", "'").replace("‘", "'")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    INTERIM.mkdir(parents=True, exist_ok=True)

    idx_path = RAW / "ted_ratings_index.csv"
    meta_path = RAW / "ted_talk_metadata.csv"
    for p in (idx_path, meta_path):
        if not p.exists():
            raise SystemExit(
                f"missing {p}. Run scripts/phase0_fetch_label_source.py first. "
                "Do not create this file by any other means.")

    idx = pd.read_csv(idx_path, engine="python", on_bad_lines="warn")
    idx.columns = [c.strip() for c in idx.columns]
    report: dict = {"generated_at_utc": datetime.now(timezone.utc).isoformat()}

    # ---------- 1. filtering ----------
    steps = [("rows in index.csv", len(idx))]

    for c in RATING_COLS + ["total_count", "Totalviews", "Video_Length_(sec)",
                            "Retention_time_in_days",
                            "Nb_Words_in_Transcript_(without_tags)"]:
        idx[c] = pd.to_numeric(idx[c], errors="coerce")

    idx = idx.dropna(subset=RATING_COLS + ["total_count", "Totalviews"])
    steps.append(("after dropping rows with unparseable ratings/views", len(idx)))

    idx = idx[idx["Is_a_Talk?"].astype(str).str.strip().str.lower() == "yes"]
    steps.append(("after Is_a_Talk? == Yes (drops music/dance/performance)",
                  len(idx)))

    idx = idx[idx["total_count"] >= MIN_RATINGS]
    steps.append((f"after total_count >= {MIN_RATINGS} ratings", len(idx)))

    # Sanity: the 14 categories should sum to total_count.
    cat_sum = idx[RATING_COLS].sum(axis=1)
    agree = float((np.abs(cat_sum - idx["total_count"]) <= 1).mean())
    report["category_sum_equals_total_count_fraction"] = round(agree, 4)

    report["filtering"] = [{"step": s, "n": int(n)} for s, n in steps]
    print("--- filtering ---")
    for s, n in steps:
        print(f"  {n:>6}  {s}")
    print(f"\n  sanity: 14 categories sum to total_count for {agree:.1%} of talks")

    # ---------- 2. confound check ----------
    props = idx[RATING_COLS].div(idx["total_count"], axis=0)
    views = idx["Totalviews"]
    age = idx["Retention_time_in_days"]

    conf = []
    for c in RATING_COLS:
        conf.append({
            "rating": c,
            "raw_vs_views": round(float(np.corrcoef(idx[c], views)[0, 1]), 4),
            "prop_vs_views": round(float(np.corrcoef(props[c], views)[0, 1]), 4),
            "raw_vs_age": round(float(np.corrcoef(idx[c], age)[0, 1]), 4),
            "prop_vs_age": round(float(np.corrcoef(props[c], age)[0, 1]), 4),
        })
    conf_df = pd.DataFrame(conf)
    means = {
        "raw_vs_views": round(float(conf_df["raw_vs_views"].abs().mean()), 4),
        "prop_vs_views": round(float(conf_df["prop_vs_views"].abs().mean()), 4),
        "raw_vs_age": round(float(conf_df["raw_vs_age"].abs().mean()), 4),
        "prop_vs_age": round(float(conf_df["prop_vs_age"].abs().mean()), 4),
    }
    report["confound_check"] = {"per_rating": conf, "mean_abs_correlation": means}
    conf_df.to_csv(OUT / "confound_check.csv", index=False)

    print("\n--- confound check (mean |r| across the 14 categories) ---")
    print(f"  raw counts  vs total views : {means['raw_vs_views']:.3f}")
    print(f"  proportions vs total views : {means['prop_vs_views']:.3f}")
    print(f"  raw counts  vs talk age    : {means['raw_vs_age']:.3f}")
    print(f"  proportions vs talk age    : {means['prop_vs_age']:.3f}")

    # ---------- 3. candidate engagement scores ----------
    cand_report = {}
    scored = idx[["Video_ID", "Title", "total_count", "Totalviews"]].copy()
    for name, (pos, neg) in CANDIDATES.items():
        score = props[pos].sum(axis=1) if pos else pd.Series(0.0, index=idx.index)
        if neg:
            score = score - props[neg].sum(axis=1)
        scored[name] = score

        lo, hi = score.quantile([1 / 3, 2 / 3])
        lab = pd.cut(score, [-np.inf, lo, hi, np.inf],
                     labels=["Low", "Medium", "High"])
        counts = lab.value_counts().reindex(["Low", "Medium", "High"])
        cand_report[name] = {
            "positive_categories": pos,
            "negative_categories": neg,
            "score_min": round(float(score.min()), 4),
            "score_max": round(float(score.max()), 4),
            "score_mean": round(float(score.mean()), 4),
            "score_std": round(float(score.std()), 4),
            "tertile_cutpoints": [round(float(lo), 4), round(float(hi), 4)],
            "tertile_counts": {k: int(v) for k, v in counts.items()},
            "corr_with_views": round(float(np.corrcoef(score, views)[0, 1]), 4),
            "corr_with_age": round(float(np.corrcoef(score, age)[0, 1]), 4),
        }
        scored[f"{name}_label"] = lab

    report["candidate_labels"] = cand_report
    print("\n--- candidate engagement constructs ---")
    for name, r in cand_report.items():
        print(f"  {name}")
        print(f"    range [{r['score_min']:.3f}, {r['score_max']:.3f}]  "
              f"mean {r['score_mean']:.3f} +/- {r['score_std']:.3f}")
        print(f"    tertiles {r['tertile_counts']}  "
              f"cutpoints {r['tertile_cutpoints']}")
        print(f"    corr with views {r['corr_with_views']:+.3f}  "
              f"with age {r['corr_with_age']:+.3f}")

    # ---------- 4. joinability to speaker+year (upper bound for audio) ----------
    meta = pd.read_csv(meta_path, engine="python", on_bad_lines="warn")
    meta.columns = [c.strip() for c in meta.columns]
    meta["_k"] = meta["headline"].map(norm_title)
    scored["_k"] = scored["Title"].map(norm_title)

    meta_u = meta.drop_duplicates("_k")
    joined = scored.merge(
        meta_u[["_k", "speaker_name", "published", "event", "public_url"]],
        on="_k", how="left")
    n_join = int(joined["speaker_name"].notna().sum())

    pub_year = pd.to_datetime(joined["published"], errors="coerce",
                              format="mixed").dt.year
    joined["speaker_year_key"] = (
        joined["speaker_name"].fillna("").str.replace(r"[^A-Za-z]", "",
                                                      regex=True)
        + "_" + pub_year.astype("Int64").astype(str)
    )
    n_key = int((joined["speaker_name"].notna() & pub_year.notna()).sum())

    report["joinability"] = {
        "scored_talks": int(len(scored)),
        "matched_to_speaker_metadata_by_title": n_join,
        "resolvable_to_speaker_year_key": n_key,
        "note": (
            "resolvable_to_speaker_year_key is the UPPER BOUND on how many "
            "talks could be joined to TED-LIUM audio (whose ids look like "
            "'AlGore_2009'). The true overlap cannot be measured until the "
            "TED-LIUM talk list is obtainable; it is gated behind a "
            "HuggingFace licence acceptance. Do not estimate it."),
    }
    print("\n--- joinability to a matched-audio key ---")
    print(f"  scored talks                          : {len(scored)}")
    print(f"  matched to speaker metadata by title  : {n_join}")
    print(f"  resolvable to speaker_year key        : {n_key}  (UPPER BOUND on "
          "audio join; true overlap unknown until TED-LIUM access is granted)")

    joined.drop(columns=["_k"]).to_csv(
        INTERIM / "phase0_scored_talks.csv", index=False)
    (OUT / "label_characterization.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {(OUT / 'label_characterization.json').relative_to(ROOT)}")
    print(f"wrote {(OUT / 'confound_check.csv').relative_to(ROOT)}")
    print(f"wrote {(INTERIM / 'phase0_scored_talks.csv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
