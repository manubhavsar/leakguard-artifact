#!/usr/bin/env python3
"""Phase 4: turn raw LLM runs into features, and prove they are reliable enough.

A single LLM score is a noisy measurement. Averaging independent runs reduces
that noise, but only reporting the average hides whether the instrument agrees
with itself. So this script does three things, in order of importance:

  1. Reliability. Cronbach's alpha and ICC(2,k) across runs on the reliability
     sample, plus a Spearman-Brown projection of how many runs are needed to
     reach alpha >= 0.80. If the instrument is not reliable, its scores should
     not enter the model, and this is where we would find that out.
  2. Features. Per-talk mean clarity and structure, with per-talk standard
     deviation and run count kept so uncertainty travels with the feature.
  3. The comparison that motivated this. Correlation of LLM clarity against our
     six classical readability features and against the engagement label,
     testing Segal et al.'s (arXiv:2604.04583) finding that LLM clarity beats
     traditional readability metrics.

Run:  python scripts/phase4_llm_clarity_aggregate.py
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
OUT = ROOT / "outputs" / "phase4"
LEDGER = PROC / "llm_clarity_raw.jsonl"

READABILITY = ["read_flesch_ease", "read_flesch_kincaid", "read_gunning_fog",
               "read_smog", "read_ari", "read_pct_difficult_words"]


def cronbach_alpha(m: np.ndarray) -> float:
    """m: talks x runs, no NaNs. Standard alpha over runs as 'items'."""
    k = m.shape[1]
    if k < 2:
        return float("nan")
    item_var = m.var(axis=0, ddof=1).sum()
    total_var = m.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return float("nan")
    return float(k / (k - 1) * (1 - item_var / total_var))


def icc2k(m: np.ndarray) -> float:
    """ICC(2,k), two-way random effects, average of k measures, absolute agreement."""
    n, k = m.shape
    if n < 2 or k < 2:
        return float("nan")
    grand = m.mean()
    ms_rows = k * ((m.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    ms_cols = n * ((m.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    resid = m - m.mean(axis=1, keepdims=True) - m.mean(axis=0, keepdims=True) + grand
    ms_err = (resid ** 2).sum() / ((n - 1) * (k - 1))
    denom = ms_rows + (ms_cols - ms_err) / n
    return float("nan") if denom == 0 else float((ms_rows - ms_err) / denom)


def spearman_brown_needed(alpha_k: float, k: int, target: float = 0.80) -> float:
    """How many runs to reach `target`, given observed alpha at k runs."""
    if not np.isfinite(alpha_k) or alpha_k <= 0 or alpha_k >= 1:
        return float("nan")
    r1 = alpha_k / (k - alpha_k * (k - 1))          # single-run reliability
    if r1 <= 0 or r1 >= 1:
        return float("nan")
    return float(target * (1 - r1) / (r1 * (1 - target)))


def main() -> int:
    if not LEDGER.exists():
        raise SystemExit(
            f"missing {LEDGER}. Run scripts/phase4_llm_clarity_scores.py first. "
            "Do not create this file any other way.")
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for line in LEDGER.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    raw = pd.DataFrame(rows)
    scored = raw[raw["clarity"].notna()].copy()
    scored["clarity"] = scored["clarity"].astype(float)
    scored["structure"] = scored["structure"].astype(float)
    scored = scored.drop_duplicates(["talk_id", "run"], keep="last")

    report: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "calls_logged": int(len(raw)),
        "calls_parsed": int(len(scored)),
        "parse_failure_rate": round(1 - len(scored) / max(len(raw), 1), 4),
        "models_used": sorted(scored["model"].dropna().unique().tolist()),
        "talks_with_any_score": int(scored["talk_id"].nunique()),
    }
    print(f"calls logged {len(raw)}, parsed {len(scored)} "
          f"({report['parse_failure_rate']:.1%} unparseable)")

    # ---------- 1. reliability, on talks with several runs ----------
    counts = scored.groupby("talk_id")["run"].nunique()
    multi = counts[counts >= 3].index
    rel: dict = {"talks_with_3plus_runs": int(len(multi))}
    if len(multi) >= 10:
        for dim in ("clarity", "structure"):
            w = (scored[scored["talk_id"].isin(multi)]
                 .pivot_table(index="talk_id", columns="run", values=dim))
            w = w.dropna(axis=1, thresh=int(0.8 * len(w))).dropna()
            if w.shape[0] >= 10 and w.shape[1] >= 3:
                m = w.to_numpy()
                a = cronbach_alpha(m)
                rel[dim] = {
                    "n_talks": int(m.shape[0]), "n_runs": int(m.shape[1]),
                    "cronbach_alpha": round(a, 4),
                    "icc_2k": round(icc2k(m), 4),
                    "mean_within_talk_sd": round(float(m.std(axis=1, ddof=1).mean()), 4),
                    "between_talk_sd": round(float(m.mean(axis=1).std(ddof=1)), 4),
                    "runs_needed_for_alpha_0.80": round(
                        spearman_brown_needed(a, m.shape[1]), 1),
                    "usable": bool(np.isfinite(a) and a >= 0.70),
                }
                r = rel[dim]
                print(f"\n{dim}: alpha={r['cronbach_alpha']} "
                      f"ICC(2,k)={r['icc_2k']} over {r['n_runs']} runs x "
                      f"{r['n_talks']} talks")
                print(f"  within-talk sd {r['mean_within_talk_sd']}, "
                      f"between-talk sd {r['between_talk_sd']}")
                print(f"  runs needed for alpha 0.80: "
                      f"{r['runs_needed_for_alpha_0.80']}")
                if not r["usable"]:
                    print("  WARNING: below 0.70 -- treat this feature as "
                          "unreliable and keep it out of the model")
    else:
        print("\nnot enough multi-run talks yet for reliability "
              "(run --mode reliability)")
    report["reliability"] = rel

    # ---------- 2. features ----------
    feats = (scored.groupby("talk_id")
             .agg(llm_clarity_mean=("clarity", "mean"),
                  llm_clarity_sd=("clarity", "std"),
                  llm_structure_mean=("structure", "mean"),
                  llm_structure_sd=("structure", "std"),
                  llm_n_runs=("run", "nunique"))
             .reset_index())
    feats["llm_clarity_structure_mean"] = (
        feats[["llm_clarity_mean", "llm_structure_mean"]].mean(axis=1))
    feats.to_csv(PROC / "llm_clarity_features.csv", index=False)
    report["features"] = {
        "talks": int(len(feats)),
        "median_runs_per_talk": float(feats["llm_n_runs"].median()),
        "clarity_mean": round(float(feats["llm_clarity_mean"].mean()), 3),
        "clarity_sd": round(float(feats["llm_clarity_mean"].std()), 3),
        "structure_mean": round(float(feats["llm_structure_mean"].mean()), 3),
    }
    print(f"\nfeatures for {len(feats)} talks "
          f"(median {feats['llm_n_runs'].median():.0f} runs each)")

    # ---------- 3. does LLM clarity beat classical readability? ----------
    tf_p, ds_p = PROC / "text_features.csv", PROC / "ted_engagement_dataset.csv"
    if tf_p.exists() and ds_p.exists() and len(feats) >= 30:
        tf = pd.read_csv(tf_p)
        ds = pd.read_csv(ds_p)[["talk_id", "engagement_label",
                                "engagement_score_debiased"]]
        j = feats.merge(tf, on="talk_id").merge(ds, on="talk_id").dropna(
            subset=["engagement_score_debiased"])
        if len(j) >= 30:
            y = j["engagement_score_debiased"]
            comp = {"n_talks": int(len(j)), "vs_engagement_spearman": {}}
            for c in ["llm_clarity_mean", "llm_structure_mean"] + READABILITY:
                if c in j:
                    comp["vs_engagement_spearman"][c] = round(
                        float(j[c].corr(y, method="spearman")), 4)
            comp["llm_clarity_vs_readability_spearman"] = {
                c: round(float(j["llm_clarity_mean"].corr(j[c], method="spearman")), 4)
                for c in READABILITY if c in j}
            best_read = max(
                (abs(v) for k, v in comp["vs_engagement_spearman"].items()
                 if k in READABILITY), default=float("nan"))
            comp["llm_clarity_beats_best_readability"] = bool(
                abs(comp["vs_engagement_spearman"].get("llm_clarity_mean", 0))
                > best_read)
            report["readability_comparison"] = comp
            print("\n|rho| with engagement score:")
            for k, v in sorted(comp["vs_engagement_spearman"].items(),
                               key=lambda x: -abs(x[1])):
                print(f"  {k:<28} {v:+.4f}")
            print(f"\nLLM clarity beats best classical readability: "
                  f"{comp['llm_clarity_beats_best_readability']}  "
                  f"(Segal et al. found it does)")

    (OUT / "llm_clarity_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {(OUT / 'llm_clarity_report.json').relative_to(ROOT)}")
    print(f"wrote {(PROC / 'llm_clarity_features.csv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
