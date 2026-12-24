#!/usr/bin/env python3
"""Phase 5: aggregate per-segment acoustic features to talk level, with a
leakage screen applied to every candidate feature.

Why a screen rather than a rule of thumb. TED-LIUM strips non-speech, so anything
derived from segment *boundaries* can encode the removed applause and laughter.
docs/AUDIT.md measured that directly: total inter-segment gap time correlates
+0.496 with (Laughter). Between-segment features are therefore never built here.

But contamination also reaches features that look purely within-segment. The
variability of speaking rate, wps_sd, correlates +0.348 with laughter, because
segments adjacent to a laugh get truncated and produce extreme words-per-second
values. That is not something a rule of thumb catches.

So every candidate feature is screened against transcript reaction-marker counts
before it is allowed into the model, and the ones that fail are recorded rather
than quietly dropped. The screen is part of the method, not a cleanup step.

Aggregation keeps mean and SD per eGeMAPS parameter. SD matters on its own terms:
monotone versus dynamic delivery is a variability property, not a mean one.

Run:  python scripts/phase5_aggregate_acoustic.py
"""
from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
ACO = ROOT / "data" / "acoustic"
OUT = ROOT / "outputs" / "phase5"

# A feature is rejected if it tracks transcribed audience reaction this strongly.
# 0.25 is a judgement call; the full table of correlations is saved so the
# threshold can be moved and its effect seen.
LEAK_RHO = 0.25

META = {"segment_id", "talk_id", "duration_sec", "sample_rate", "n_words",
        "words_per_sec", "error", "split"}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    src = ACO / "tedlium_segment_features.parquet"
    if not src.exists():
        raise SystemExit(f"missing {src}; run scripts/phase2_extract_acoustic.py")

    seg = pd.read_parquet(src)
    seg = seg[seg["error"].isna()] if "error" in seg else seg
    feat_cols = [c for c in seg.columns if c not in META]
    print(f"{len(seg):,} segments, {len(feat_cols)} eGeMAPS parameters, "
          f"{seg.talk_id.nunique():,} talks")

    # ---- aggregate: mean and SD per parameter, plus within-segment pacing ----
    agg = seg.groupby("talk_id")[feat_cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    extra = seg.groupby("talk_id").agg(
        ac_n_segments=("duration_sec", "size"),
        ac_speech_sec=("duration_sec", "sum"),
        ac_seg_dur_mean=("duration_sec", "mean"),
        ac_seg_dur_sd=("duration_sec", "std"),
        ac_wps_mean=("words_per_sec", "mean"),
        ac_wps_sd=("words_per_sec", "std"),
    )
    talk = agg.join(extra).reset_index()
    # talk-level speech rate from totals, immune to per-segment truncation
    talk["ac_words_per_sec_overall"] = (
        seg.groupby("talk_id")["n_words"].sum().values
        / seg.groupby("talk_id")["duration_sec"].sum().values)
    print(f"aggregated to {len(talk):,} talks x {talk.shape[1]-1} features")

    # ---- join to labels and reaction-marker counts ----
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    d["n_applause"] = d.transcript.fillna("").str.count(r"\(Applause\)")
    d["n_laugh"] = d.transcript.fillna("").str.count(r"\(Laughter\)")
    lab = d[["talk_id", "tedlium_talk_id", "n_applause", "n_laugh",
             "engagement_label", "engagement_score_debiased"]].dropna(
        subset=["tedlium_talk_id"])
    m = talk.merge(lab, left_on="talk_id", right_on="tedlium_talk_id",
                   suffixes=("", "_lab"))
    print(f"joined to labels: {len(m):,} talks")

    cand = [c for c in talk.columns if c != "talk_id"]

    # ---- the screen ----
    rows = []
    for c in cand:
        s = m[c]
        if s.notna().sum() < 100 or s.nunique() < 5:
            rows.append({"feature": c, "rho_applause": np.nan,
                         "rho_laughter": np.nan, "rho_label": np.nan,
                         "kept": False, "reason": "degenerate"})
            continue
        ra = float(s.corr(m.n_applause, method="spearman"))
        rl = float(s.corr(m.n_laugh, method="spearman"))
        ry = float(s.corr(m.engagement_score_debiased, method="spearman"))
        bad = max(abs(ra), abs(rl)) > LEAK_RHO
        rows.append({"feature": c, "rho_applause": round(ra, 4),
                     "rho_laughter": round(rl, 4), "rho_label": round(ry, 4),
                     "kept": not bad,
                     "reason": "reaction-marker leakage" if bad else "ok"})
    screen = pd.DataFrame(rows)
    kept = screen[screen.kept].feature.tolist()
    rejected = screen[~screen.kept]

    print(f"\n--- leakage screen (|rho| with (Laughter)/(Applause) > {LEAK_RHO}) ---")
    print(f"  candidates {len(cand)}   kept {len(kept)}   rejected {len(rejected)}")
    if len(rejected):
        print("  rejected:")
        for _, r in rejected.sort_values("rho_laughter", key=abs,
                                         ascending=False).head(12).iterrows():
            print(f"    {r.feature:<44} applause={r.rho_applause:+.3f} "
                  f"laughter={r.rho_laughter:+.3f} ({r.reason})")

    top = screen[screen.kept].reindex(
        screen[screen.kept].rho_label.abs().sort_values(ascending=False).index)
    print("\n  strongest CLEAN acoustic correlates of engagement:")
    for _, r in top.head(10).iterrows():
        print(f"    {r.feature:<44} rho(label)={r.rho_label:+.4f}")

    # Save both sets so the screen's effect on results is itself measurable.
    out_all = m[["talk_id", "talk_id_lab"] + cand].rename(
        columns={"talk_id": "tedlium_talk_id", "talk_id_lab": "talk_id"})
    out_all.to_csv(PROC / "acoustic_features_all.csv", index=False)
    out_kept = m[["talk_id_lab"] + kept].rename(columns={"talk_id_lab": "talk_id"})
    out_kept.to_csv(PROC / "acoustic_features.csv", index=False)
    screen.to_csv(OUT / "acoustic_leakage_screen.csv", index=False)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "segments": int(len(seg)),
        "talks_aggregated": int(len(talk)),
        "talks_joined_to_labels": int(len(m)),
        "egemaps_parameters": len(feat_cols),
        "candidate_features": len(cand),
        "leak_threshold_rho": LEAK_RHO,
        "kept": len(kept),
        "rejected": int(len(rejected)),
        "rejected_features": rejected.feature.tolist(),
        "note": ("Between-segment gap features were never constructed: "
                 "docs/AUDIT.md shows total gap time correlates +0.496 with "
                 "(Laughter). This screen catches the subtler cases, such as "
                 "speaking-rate variance inflated by laugh-truncated segments."),
    }
    (OUT / "acoustic_aggregation.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {(PROC / 'acoustic_features.csv').relative_to(ROOT)} "
          f"({len(m)} talks x {len(kept)} screened features)")
    print(f"wrote {(PROC / 'acoustic_features_all.csv').relative_to(ROOT)} "
          "(unscreened, for the ablation)")
    print(f"wrote {(OUT / 'acoustic_leakage_screen.csv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
