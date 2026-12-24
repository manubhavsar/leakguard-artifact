#!/usr/bin/env python3
"""Phase 1, step 3: build the canonical engagement dataset.

One row per talk, carrying transcript, matched-audio key, and an engagement
label derived ONLY from external viewer ratings. Nothing this project computes
enters the label.

Pipeline
--------
1. Load TED metadata + transcripts; parse the 14-category viewer ratings.
2. Cross-validate rating counts against an independent crawl (ROC-HCI) to
   establish provenance rather than trusting a single mirror.
3. Filter to single-speaker, non-performance talks with enough ratings and text.
4. Normalise ratings two ways and empirically pick the one that better removes
   the popularity confound:
     (a) per million views          -- Kerz, Qiao & Wiechmann (WASSA 2021)
     (b) share of that talk's ratings -- Tanveer et al. (arXiv:1905.08392)
5. Composite engagement = positive categories - negative categories, following
   the positive/negative split of Weninger, Staudt & Schuller (2013).
6. Debias: regress the composite on talk duration, talk age and speaker's prior
   TED talk count; keep the residual. Report coefficients and R^2.
7. Tertile-bin the residual into Low / Medium / High. Save thresholds.
8. Join to TED-LIUM release 3 talk ids to mark which talks have matched audio.

Run:  python scripts/phase1_build_dataset.py
"""
from __future__ import annotations

import ast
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
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase1"

# Weninger-style valence split over the 14 TED rating categories.
# "Informative" is deliberately EXCLUDED from the composite: it is a judgement
# about content utility, not about whether the audience stayed engaged (a talk
# can be informative and dull). A sensitivity variant that counts it as positive
# is reported alongside.
POSITIVE = ["Fascinating", "Inspiring", "Jaw-dropping", "Funny", "Beautiful",
            "Courageous", "Ingenious", "Persuasive"]
NEGATIVE = ["Confusing", "Longwinded", "Unconvincing", "Obnoxious", "OK"]
NEUTRAL = ["Informative"]
ALL_RATINGS = POSITIVE + NEGATIVE + NEUTRAL

MIN_RATINGS = 100     # enough viewer annotations for a stable proportion
MIN_WORDS = 450       # Tanveer et al. threshold, drops fragments/performances
PERFORMANCE_TAGS = {"live music", "music", "dance", "performance",
                    "entertainment"}


def norm_title(s: str) -> str:
    s = str(s).lower().replace("’", "'").replace("‘", "'")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s).split())


def norm_speaker(s: str) -> str:
    return re.sub(r"[^a-z]", "", str(s).lower())


def ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Plain least squares with intercept. Returns (coefs, R^2, residuals)."""
    Xd = np.column_stack([np.ones(len(X)), X])
    coef, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    pred = Xd @ coef
    resid = y - pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return coef, 1.0 - ss_res / ss_tot, resid


def main() -> int:
    for d in (INTERIM, PROC, OUT):
        d.mkdir(parents=True, exist_ok=True)
    report: dict = {"generated_at_utc": datetime.now(timezone.utc).isoformat()}

    # ---------------- 1. load ----------------
    main_p, tr_p = RAW / "ted_main.csv", RAW / "ted_transcripts.csv"
    for p in (main_p, tr_p):
        if not p.exists():
            raise SystemExit(f"missing {p}. Run scripts/phase1_fetch_text_sources.py")
    df = pd.read_csv(main_p)
    tr = pd.read_csv(tr_p)
    print(f"ted_main: {df.shape}   transcripts: {tr.shape}")

    ratings = df["ratings"].map(ast.literal_eval)
    for cat in ALL_RATINGS:
        df[cat] = ratings.map(
            lambda lst, c=cat: next((d["count"] for d in lst if d["name"] == c), 0))
    df["total_ratings"] = df[ALL_RATINGS].sum(axis=1)

    tr = tr.drop_duplicates("url", keep="first")
    df = df.merge(tr, on="url", how="left")
    df["transcript"] = df["transcript"].fillna("")
    df["n_words"] = df["transcript"].str.split().map(len)

    # ---------------- 2. provenance cross-validation ----------------
    idx_p = RAW / "ted_ratings_index.csv"
    xval: dict = {"performed": False}
    if idx_p.exists():
        roc = pd.read_csv(idx_p, engine="python", on_bad_lines="skip")
        roc.columns = [c.strip() for c in roc.columns]
        roc_map = {"beautiful": "Beautiful", "funny": "Funny",
                   "ingenious": "Ingenious", "ok": "OK",
                   "fascinating": "Fascinating", "persuasive": "Persuasive",
                   "inspiring": "Inspiring", "longwinded": "Longwinded",
                   "informative": "Informative", "jaw-dropping": "Jaw-dropping",
                   "obnoxious": "Obnoxious", "confusing": "Confusing",
                   "courageous": "Courageous", "unconvincing": "Unconvincing"}
        roc = roc.rename(columns=roc_map)
        for c in list(roc_map.values()) + ["total_count"]:
            roc[c] = pd.to_numeric(roc[c], errors="coerce")
        roc["_k"] = roc["Title"].map(norm_title)
        a = df.assign(_k=df["title"].map(norm_title)).drop_duplicates("_k")
        b = roc.dropna(subset=["total_count"]).drop_duplicates("_k")
        j = a.merge(b, on="_k", suffixes=("_kag", "_roc"))
        j = j[(j["total_ratings"] >= MIN_RATINGS) & (j["total_count"] >= MIN_RATINGS)]
        per_cat = {}
        for c in ALL_RATINGS:
            pa = j[f"{c}_kag"] / j["total_ratings"]
            pb = j[f"{c}_roc"] / j["total_count"]
            per_cat[c] = round(float(np.corrcoef(pa, pb)[0, 1]), 4)
        xval = {
            "performed": True,
            "talks_matched_by_title": int(len(j)),
            "pearson_r_of_rating_share_per_category": per_cat,
            "mean_r": round(float(np.mean(list(per_cat.values()))), 4),
            "interpretation": (
                "Two independent crawls of ted.com. High agreement means the "
                "mirrored Kaggle file is not a corrupted or fabricated copy."),
        }
        print(f"\n--- provenance cross-validation vs independent ROC-HCI crawl ---")
        print(f"  talks matched by title : {len(j)}")
        print(f"  mean Pearson r across 14 rating shares : {xval['mean_r']:.4f}")
        print(f"  min category r : {min(per_cat.values()):.4f} "
              f"({min(per_cat, key=per_cat.get)})")
    report["provenance_cross_validation"] = xval

    # ---------------- 3. filtering ----------------
    steps = [("talks in ted_main.csv", len(df))]
    df = df[df["num_speaker"] == 1]
    steps.append(("after single-speaker only", len(df)))
    tags_low = df["tags"].map(lambda s: {t.strip().lower()
                                         for t in ast.literal_eval(s)})
    df = df[~tags_low.map(lambda s: bool(s & PERFORMANCE_TAGS))]
    steps.append(("after dropping music/dance/performance tags", len(df)))
    df = df[df["n_words"] >= MIN_WORDS]
    steps.append((f"after transcript >= {MIN_WORDS} words", len(df)))
    df = df[df["total_ratings"] >= MIN_RATINGS]
    steps.append((f"after >= {MIN_RATINGS} viewer ratings", len(df)))
    df = df.reset_index(drop=True)
    report["filtering"] = [{"step": s, "n": int(n)} for s, n in steps]
    print("\n--- filtering ---")
    for s, n in steps:
        print(f"  {n:>6}  {s}")

    # ---------------- 4. normalisation comparison ----------------
    views = df["views"].astype(float)
    film = pd.to_datetime(df["film_date"], unit="s")
    pub = pd.to_datetime(df["published_date"], unit="s")
    CRAWL = pd.Timestamp("2017-09-21")
    age_days = (CRAWL - pub).dt.days.astype(float)
    dur = df["duration"].astype(float)

    per_mv = df[ALL_RATINGS].div(views / 1e6, axis=0)
    share = df[ALL_RATINGS].div(df["total_ratings"], axis=0)

    norm_cmp = {}
    for name, mat in (("per_million_views", per_mv), ("share_of_ratings", share)):
        rs = [abs(float(np.corrcoef(mat[c], views)[0, 1])) for c in ALL_RATINGS]
        ra = [abs(float(np.corrcoef(mat[c], age_days)[0, 1])) for c in ALL_RATINGS]
        norm_cmp[name] = {"mean_abs_r_vs_views": round(float(np.mean(rs)), 4),
                          "mean_abs_r_vs_age": round(float(np.mean(ra)), 4)}
    raw_r = [abs(float(np.corrcoef(df[c], views)[0, 1])) for c in ALL_RATINGS]
    norm_cmp["raw_counts"] = {
        "mean_abs_r_vs_views": round(float(np.mean(raw_r)), 4),
        "mean_abs_r_vs_age": round(float(np.mean(
            [abs(float(np.corrcoef(df[c], age_days)[0, 1])) for c in ALL_RATINGS])), 4)}
    # Select on BOTH confounds, not views alone: per-million-views scores well
    # against views but leaves a large talk-age confound, because older talks
    # accumulate a different ratings-per-view rate.
    chosen = min(("per_million_views", "share_of_ratings"),
                 key=lambda k: (norm_cmp[k]["mean_abs_r_vs_views"]
                                + norm_cmp[k]["mean_abs_r_vs_age"]) / 2)
    norm_cmp["selection_criterion"] = "lowest mean of (|r| vs views, |r| vs age)"
    norm_cmp["chosen"] = chosen
    report["normalisation_comparison"] = norm_cmp
    print("\n--- normalisation: mean |r| of the 14 categories with popularity ---")
    for k in ("raw_counts", "per_million_views", "share_of_ratings"):
        v = norm_cmp[k]
        print(f"  {k:<20} vs views {v['mean_abs_r_vs_views']:.3f}   "
              f"vs age {v['mean_abs_r_vs_age']:.3f}")
    print(f"  -> chosen: {chosen} (lower popularity confound)")

    norm = share if chosen == "share_of_ratings" else per_mv

    # ---------------- 5. composite ----------------
    composite = norm[POSITIVE].sum(axis=1) - norm[NEGATIVE].sum(axis=1)
    composite_sens = (norm[POSITIVE + NEUTRAL].sum(axis=1)
                      - norm[NEGATIVE].sum(axis=1))
    df["raw_composite_score"] = composite
    df["composite_incl_informative"] = composite_sens

    # ---------------- 6. debias ----------------
    # Count only talks by the same speaker published BEFORE this one, so the
    # confound is "how established was this speaker at publication time".
    spk = df["main_speaker"].map(norm_speaker)
    order = pd.DataFrame({"spk": spk, "pub": pub.values})
    prior = order.groupby("spk")["pub"].rank(method="first").astype(float) - 1.0
    df["speaker_prior_talks"] = prior.values
    conf_names = ["log_duration_sec", "talk_age_days", "speaker_prior_talks"]
    X = np.column_stack([np.log(dur.values), age_days.values, prior.values])
    coef, r2, resid = ols(X, composite.values)
    df["engagement_score_debiased"] = resid

    report["debiasing_regression"] = {
        "target": f"composite engagement ({chosen})",
        "predictors": conf_names,
        "intercept": round(float(coef[0]), 6),
        "coefficients": {n: round(float(c), 8)
                         for n, c in zip(conf_names, coef[1:])},
        "r_squared": round(float(r2), 6),
        "note": ("R^2 is the share of composite variance explained by fame/"
                 "format confounds. It is small by design; the residual is the "
                 "part of audience response not attributable to them."),
        "residual_corr_with_views": round(
            float(np.corrcoef(resid, views)[0, 1]), 4),
        "composite_corr_with_views": round(
            float(np.corrcoef(composite, views)[0, 1]), 4),
    }

    # Sensitivity variant: also residualise on log(views). NOT the primary label.
    # After share-normalisation the remaining composite/views correlation is
    # plausibly a genuine effect (talks audiences find compelling do get watched
    # more), so removing it risks deleting real signal rather than bias. We save
    # it so the choice can be revisited without re-deriving anything.
    X_v = np.column_stack([X, np.log(views.values)])
    coef_v, r2_v, resid_v = ols(X_v, composite.values)
    df["engagement_score_debiased_inclviews"] = resid_v
    report["debiasing_sensitivity_including_log_views"] = {
        "predictors": conf_names + ["log_views"],
        "coefficients": {n: round(float(c), 8) for n, c in
                         zip(conf_names + ["log_views"], coef_v[1:])},
        "r_squared": round(float(r2_v), 6),
        "residual_corr_with_views": round(
            float(np.corrcoef(resid_v, views)[0, 1]), 4),
        "spearman_vs_primary_residual": round(float(
            pd.Series(resid).corr(pd.Series(resid_v), method="spearman")), 4),
    }
    sv = report["debiasing_sensitivity_including_log_views"]
    print(f"\n--- sensitivity: also residualising on log(views) ---")
    print(f"  R^2 {sv['r_squared']:.6f}   residual corr with views "
          f"{sv['residual_corr_with_views']:+.4f}")
    print(f"  Spearman vs primary residual: "
          f"{sv['spearman_vs_primary_residual']:+.4f}  (saved, not used)")
    print("\n--- debiasing regression (OLS, composite ~ confounds) ---")
    print(f"  intercept              {coef[0]:+.6f}")
    for n, c in zip(conf_names, coef[1:]):
        print(f"  {n:<22} {c:+.8f}")
    print(f"  R^2                    {r2:.6f}")
    print(f"  corr with views: composite {report['debiasing_regression']['composite_corr_with_views']:+.4f}"
          f"  ->  residual {report['debiasing_regression']['residual_corr_with_views']:+.4f}")

    # ---------------- 7. tertile bins ----------------
    lo, hi = np.quantile(resid, [1 / 3, 2 / 3])
    df["engagement_label"] = pd.cut(resid, [-np.inf, lo, hi, np.inf],
                                    labels=["Low", "Medium", "High"])
    counts = df["engagement_label"].value_counts().reindex(
        ["Low", "Medium", "High"])
    report["labeling"] = {
        "method": "tertiles of the debiased composite",
        "thresholds": {"low_upper": round(float(lo), 6),
                       "medium_upper": round(float(hi), 6)},
        "class_counts": {k: int(v) for k, v in counts.items()},
        "class_proportions": {k: round(float(v) / len(df), 4)
                              for k, v in counts.items()},
    }
    print("\n--- engagement label ---")
    print(f"  thresholds: Low <= {lo:.6f} < Medium <= {hi:.6f} < High")
    for k, v in counts.items():
        print(f"  {k:<8} {v:>5}  ({v / len(df):.1%})")

    # ---------------- 8. audio join ----------------
    tl_p = INTERIM / "tedlium_talk_ids.csv"
    df["speaker_key"] = df["main_speaker"].map(norm_speaker)
    df["film_year"] = film.dt.year
    df["publish_year"] = pub.dt.year

    audio: dict = {"performed": False}
    if tl_p.exists():
        tl = pd.read_csv(tl_p)
        # TED-LIUM ids look like BrianGreene_2005 or BirkeBaehr_2010X, where the
        # optional trailing letter is the event code (X=TEDx, G=TEDGlobal, ...).
        parsed = tl["talk_id"].str.extract(r"^(?P<spk>[A-Za-z\-']+)_(?P<yr>\d{4})")
        tl["spk_key"] = parsed["spk"].map(norm_speaker)
        tl["yr"] = pd.to_numeric(parsed["yr"], errors="coerce")
        lut: dict[tuple[str, int], str] = {}
        for _, r in tl.dropna(subset=["yr"]).iterrows():
            lut.setdefault((r["spk_key"], int(r["yr"])), r["talk_id"])

        def find(row):
            for y in (row["film_year"], row["publish_year"],
                      row["film_year"] + 1, row["film_year"] - 1):
                hit = lut.get((row["speaker_key"], int(y)))
                if hit:
                    return hit
            return None

        df["talk_id"] = (df["url"].str.strip().str.rstrip("/")
                         .str.rsplit("/", n=1).str[-1])
        ver_p = OUT / "audio_join_verification.csv"
        if ver_p.exists():
            # Authoritative: every pairing confirmed by transcript overlap against
            # TED-LIUM's own text, one-to-one enforced. Speaker+year alone let
            # two talks claim one recording; this resolves that.
            ver = pd.read_csv(ver_p)
            ok = ver[ver["accepted"].astype(bool)]
            df["tedlium_talk_id"] = df["talk_id"].map(
                dict(zip(ok["talk_id"].str.strip(), ok["best_tedlium_id"])))
            join_basis = "text-verified (scripts/phase1_verify_audio_join.py)"
        else:
            df["tedlium_talk_id"] = df.apply(find, axis=1)
            join_basis = ("PROVISIONAL speaker+year heuristic — run "
                          "scripts/phase1_verify_audio_join.py to verify")
        print(f"  join basis: {join_basis}")
        n_audio = int(df["tedlium_talk_id"].notna().sum())
        df = df.merge(tl[["talk_id", "n_segments", "split"]]
                      .rename(columns={"talk_id": "tedlium_talk_id",
                                       "n_segments": "audio_n_segments",
                                       "split": "audio_split"}),
                      on="tedlium_talk_id", how="left")
        audio = {
            "performed": True,
            "join_basis": join_basis,
            "tedlium_talks_available": int(len(tl)),
            "labelled_talks": int(len(df)),
            "matched_with_audio": n_audio,
            "match_rate": round(n_audio / len(df), 4),
            "label_balance_of_matched_subset": {
                k: int(v) for k, v in
                df[df["tedlium_talk_id"].notna()]["engagement_label"]
                .value_counts().reindex(["Low", "Medium", "High"]).items()},
        }
        print("\n--- matched audio join (TED-LIUM release 3) ---")
        print(f"  TED-LIUM talks available : {len(tl)}")
        print(f"  labelled talks           : {len(df)}")
        print(f"  matched (text + audio)   : {n_audio}  "
              f"({n_audio / len(df):.1%})")
        print(f"  label balance of matched subset: "
              f"{audio['label_balance_of_matched_subset']}")

        # Is audio missing at random with respect to the label? If talks with
        # audio were systematically more engaging, the multimodal subset would
        # not be comparable to the text-only set.
        from scipy.stats import chi2_contingency
        ct = pd.crosstab(df["engagement_label"], df["tedlium_talk_id"].notna())
        chi2, p, dof, _ = chi2_contingency(ct)
        audio["missingness_independence_test"] = {
            "test": "chi-square, engagement_label x has_audio",
            "chi2": round(float(chi2), 4), "dof": int(dof),
            "p_value": round(float(p), 4),
            "independent_at_0.05": bool(p > 0.05),
            "contingency": {str(k): {str(kk): int(vv) for kk, vv in v.items()}
                            for k, v in ct.to_dict("index").items()},
        }
        print(f"  audio-missingness independence: chi2={chi2:.3f} "
              f"p={p:.4f} -> {'independent' if p > 0.05 else 'NOT independent'}")
    else:
        df["tedlium_talk_id"] = None
        df["audio_n_segments"] = np.nan
        print("\n--- matched audio join SKIPPED: run "
              "scripts/phase1_probe_audio_coverage.py first ---")
    report["audio_join"] = audio

    # ---------------- 9. canonical output ----------------
    df["talk_id"] = (df["url"].str.strip().str.rstrip("/")
                     .str.rsplit("/", n=1).str[-1])
    df["publish_date"] = pub.dt.strftime("%Y-%m-%d")
    cols = ["talk_id", "title", "speaker", "transcript", "tedlium_talk_id",
            "audio_n_segments", "engagement_label", "raw_composite_score",
            "engagement_score_debiased", "engagement_score_debiased_inclviews",
            "composite_incl_informative",
            "views", "comments", "duration_sec", "publish_date", "film_year",
            "speaker_prior_talks", "total_ratings", "n_words"] + ALL_RATINGS
    df["speaker"] = df["main_speaker"]
    df["duration_sec"] = dur
    canon = df[cols]
    canon.to_csv(PROC / "ted_engagement_dataset.csv", index=False)

    (OUT / "phase1_report.json").write_text(json.dumps(report, indent=2))

    ex_cols = ["talk_id", "speaker", "engagement_label", "raw_composite_score",
               "engagement_score_debiased", "views", "total_ratings"]
    examples = canon.sort_values("engagement_score_debiased").iloc[
        [0, len(canon) // 4, len(canon) // 2, 3 * len(canon) // 4, len(canon) - 1]]
    examples[ex_cols].to_csv(OUT / "example_talks.csv", index=False)

    print(f"\nwrote {(PROC / 'ted_engagement_dataset.csv').relative_to(ROOT)}  "
          f"({len(canon)} rows x {len(cols)} cols)")
    print(f"wrote {(OUT / 'phase1_report.json').relative_to(ROOT)}")
    print(f"wrote {(OUT / 'example_talks.csv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
