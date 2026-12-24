#!/usr/bin/env python3
"""Phase 5b: richer acoustic aggregation — recover what mean/SD threw away.

Phase 5a reduced each talk to the mean and SD of every eGeMAPS parameter. That
representation lost all temporal structure, and the ablation found aggregated
prosody adds nothing significant over language. Tanveer et al. did NOT aggregate:
they fed per-sentence prosody contours to a 1D CNN. So the null result may be
about our aggregation rather than about prosody, and that is testable without
re-downloading anything — the per-segment table is already on disk.

Three additions, each with a reason:

  distribution   p10 / p50 / p90 per parameter. A speaker who is mostly flat but
                 spikes occasionally has the same mean and SD as one who varies
                 steadily; percentiles separate them.
  arc            mean over the last third minus the first third. Delivery that
                 builds differs from delivery that fades, and both can share a
                 talk-level mean. This is the acoustic analogue of the sentiment
                 contour already used on the text side.
  thirds         mean within each third, so the model can see shape rather than
                 only endpoints.

Every new feature goes through the same reaction-marker leakage screen as before
(docs/AUDIT.md), because the arc and thirds features are computed over segment
ORDER, and segment boundaries are placed at silences.

Feature count rises to roughly 5x, which on 1,852 talks needs in-fold feature
selection rather than raw fitting — that is handled in the ablation, not here.

Run:  python scripts/phase5_aggregate_acoustic_v2.py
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
LEAK_RHO = 0.25

META = {"segment_id", "talk_id", "duration_sec", "sample_rate", "n_words",
        "words_per_sec", "error", "split"}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    seg = pd.read_parquet(ACO / "tedlium_segment_features.parquet")
    seg = seg[seg["error"].isna()] if "error" in seg else seg
    params = [c for c in seg.columns if c not in META]

    # segment order within a talk, from the start time encoded in the id
    st = seg.segment_id.str.extract(r"-([\d.]+)-[\d.]+-")[0]
    seg["_t"] = pd.to_numeric(st, errors="coerce")
    seg = seg.sort_values(["talk_id", "_t"])
    seg["_rank"] = seg.groupby("talk_id").cumcount()
    seg["_n"] = seg.groupby("talk_id")["_rank"].transform("max") + 1
    seg["_third"] = np.minimum((seg._rank / seg._n * 3).astype(int), 2)
    print(f"{len(seg):,} segments, {len(params)} parameters, "
          f"{seg.talk_id.nunique():,} talks")

    g = seg.groupby("talk_id")
    parts = [g[params].agg(["mean", "std"])]
    parts[0].columns = [f"{c}_{s}" for c, s in parts[0].columns]

    q = g[params].quantile([0.1, 0.5, 0.9]).unstack()
    q.columns = [f"{c}_p{int(p*100)}" for c, p in q.columns]
    parts.append(q)
    print(f"  + percentiles: {q.shape[1]} features")

    thirds = seg.groupby(["talk_id", "_third"])[params].mean().unstack("_third")
    thirds.columns = [f"{c}_t{int(t)}" for c, t in thirds.columns]
    parts.append(thirds)
    print(f"  + thirds: {thirds.shape[1]} features")

    arc = pd.DataFrame(index=thirds.index)
    for c in params:
        a, b = f"{c}_t0", f"{c}_t2"
        if a in thirds and b in thirds:
            arc[f"{c}_arc"] = thirds[b] - thirds[a]
    parts.append(arc)
    print(f"  + arc (last third - first third): {arc.shape[1]} features")

    extra = g.agg(ac_n_segments=("duration_sec", "size"),
                  ac_speech_sec=("duration_sec", "sum"),
                  ac_seg_dur_mean=("duration_sec", "mean"),
                  ac_seg_dur_sd=("duration_sec", "std"),
                  ac_wps_mean=("words_per_sec", "mean"),
                  ac_wps_sd=("words_per_sec", "std"))
    parts.append(extra)

    talk = pd.concat(parts, axis=1).reset_index()
    cand = [c for c in talk.columns if c != "talk_id"]
    print(f"total candidate features: {len(cand)}")

    # ---- same leakage screen, applied to everything ----
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    d["n_applause"] = d.transcript.fillna("").str.count(r"\(Applause\)")
    d["n_laugh"] = d.transcript.fillna("").str.count(r"\(Laughter\)")
    lab = d[["talk_id", "tedlium_talk_id", "n_applause", "n_laugh",
             "engagement_score_debiased"]].dropna(subset=["tedlium_talk_id"])
    m = talk.merge(lab, left_on="talk_id", right_on="tedlium_talk_id",
                   suffixes=("", "_lab"))
    print(f"joined to labels: {len(m):,}")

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
    rej = screen[~screen.kept]
    print(f"\n--- leakage screen ---")
    print(f"  candidates {len(cand)}  kept {len(kept)}  rejected {len(rej)}")
    by_kind = rej.feature.str.extract(r"_(mean|std|p10|p50|p90|t0|t1|t2|arc)$")[0]
    print("  rejections by aggregate type:")
    print("   ", dict(by_kind.value_counts()))

    top = screen[screen.kept].reindex(
        screen[screen.kept].rho_label.abs().sort_values(ascending=False).index)
    print("\n  strongest CLEAN correlates of engagement:")
    for _, r in top.head(10).iterrows():
        print(f"    {r.feature:<48} rho={r.rho_label:+.4f}")
    newkind = top.head(30).feature.str.extract(r"_(mean|std|p10|p50|p90|t0|t1|t2|arc)$")[0]
    print(f"\n  aggregate types among the top 30: {dict(newkind.value_counts())}")

    m[["talk_id_lab"] + kept].rename(columns={"talk_id_lab": "talk_id"}).to_csv(
        PROC / "acoustic_features_v2.csv", index=False)
    screen.to_csv(OUT / "acoustic_leakage_screen_v2.csv", index=False)
    (OUT / "acoustic_aggregation_v2.json").write_text(json.dumps({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_features": len(cand), "kept": len(kept),
        "rejected": int(len(rej)),
        "rejections_by_aggregate_type": {k: int(v) for k, v in
                                         by_kind.value_counts().items()},
        "leak_threshold_rho": LEAK_RHO,
    }, indent=2))
    print(f"\nwrote {(PROC/'acoustic_features_v2.csv').relative_to(ROOT)} "
          f"({len(m)} talks x {len(kept)} features)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
