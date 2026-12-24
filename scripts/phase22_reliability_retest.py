#!/usr/bin/env python3
"""Phase 22: re-test the LLM clarity null with a reliable instrument.

The paper's LLM finding is negative -- clarity scored by an LLM does not beat
classical readability on our label -- and the standing objection is that the
measurement was too noisy to find anything: one draw per talk, Cronbach's
alpha 0.335, roughly two thirds noise. Disattenuation answers that
statistically. Eight runs per talk answers it directly.

360 talks, stratified by label, scored eight times each. Two things get
measured:

  reliability   alpha at 8 runs on these talks, against the 0.335 the
                single-run feature carries and the 0.883 the 15-run
                sub-study reported.

  the claim     the clarity-engagement correlation computed three ways on the
                SAME 360 talks: one run, eight-run mean, and the
                disattenuated single-run estimate the paper reports. Holding
                the talks fixed isolates measurement precision as the only
                thing that changes, which is what the objection is about.

If the null is an artifact of noise, averaging eight draws is where it breaks.

Run:  python scripts/phase22_reliability_retest.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase22"
LEDGER = PROC / "llm_clarity_multirun.jsonl"

READABILITY = ["read_flesch_ease", "read_flesch_kincaid", "read_gunning_fog",
               "read_smog", "read_ari", "read_pct_difficult_words"]


def cronbach_alpha(M: np.ndarray) -> float:
    """M: talks x runs. Standard alpha over runs treated as items."""
    k = M.shape[1]
    item_var = M.var(axis=0, ddof=1).sum()
    total_var = M.sum(axis=1).var(ddof=1)
    if total_var <= 0:
        return float("nan")
    return float((k / (k - 1)) * (1 - item_var / total_var))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for line in LEDGER.open():
        r = json.loads(line)
        if r.get("clarity") is not None:
            rows.append((r["talk_id"], int(r["run"]), float(r["clarity"])))
    df = pd.DataFrame(rows, columns=["talk_id", "run", "clarity"])
    wide = df.pivot_table(index="talk_id", columns="run", values="clarity",
                          aggfunc="first").dropna()
    print(f"talks with complete runs: {len(wide)}  runs each: {wide.shape[1]}")

    M = wide.to_numpy()
    a8 = cronbach_alpha(M)
    # Spearman-Brown backs out the single-run reliability implied by alpha_8
    a1 = a8 / (wide.shape[1] - (wide.shape[1] - 1) * a8) if a8 < 1 else float("nan")
    print(f"\nreliability on these 360 talks")
    print(f"  Cronbach alpha at {wide.shape[1]} runs : {a8:.4f}")
    print(f"  implied single-run alpha        : {a1:.4f}")
    print(f"  (paper reported 0.335 single-run, 0.883 at 15 runs)")

    ds = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    m = (ds[["talk_id", "engagement_score_debiased"]]
         .merge(tf, on="talk_id").set_index("talk_id"))
    common = wide.index.intersection(m.index)
    m = m.loc[common]
    wide = wide.loc[common]
    print(f"\njoined to label + readability: {len(common)} talks")

    y = m["engagement_score_debiased"]
    one_run = wide.iloc[:, 0]
    eight_mean = wide.mean(axis=1)

    rho_1 = spearmanr(one_run, y).statistic
    rho_8 = spearmanr(eight_mean, y).statistic
    rho_1_disatt = rho_1 / math.sqrt(a1) if a1 and a1 > 0 else float("nan")

    best_read, best_rho = None, 0.0
    read_rhos = {}
    for c in READABILITY:
        if c in m:
            r = spearmanr(m[c], y).statistic
            read_rhos[c] = round(float(r), 4)
            if abs(r) > abs(best_rho):
                best_read, best_rho = c, r

    print(f"\nclarity-engagement correlation, same {len(common)} talks")
    print(f"  1 run                       rho {rho_1:+.4f}")
    print(f"  8-run mean                  rho {rho_8:+.4f}")
    print(f"  1 run, disattenuated        rho {rho_1_disatt:+.4f}")
    print(f"  best classical readability  rho {best_rho:+.4f}  ({best_read})")

    beats = abs(rho_8) > abs(best_rho)
    print(f"\n  does the 8-run clarity feature beat classical readability? "
          f"{'YES' if beats else 'NO'}")
    print(f"  gap: |{rho_8:.4f}| vs |{best_rho:.4f}| = {abs(rho_8)-abs(best_rho):+.4f}")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_talks": int(len(common)), "runs_per_talk": int(wide.shape[1]),
        "alpha_8run": round(float(a8), 4),
        "implied_single_run_alpha": round(float(a1), 4),
        "rho_one_run": round(float(rho_1), 4),
        "rho_eight_run_mean": round(float(rho_8), 4),
        "rho_one_run_disattenuated": round(float(rho_1_disatt), 4),
        "best_readability_feature": best_read,
        "best_readability_rho": round(float(best_rho), 4),
        "readability_rhos": read_rhos,
        "clarity_beats_readability_at_8_runs": bool(beats),
        "verdict": ("null holds under a reliable instrument"
                    if not beats else
                    "null was a measurement artifact -- clarity wins at 8 runs"),
    }
    (OUT / "reliability_retest.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {(OUT / 'reliability_retest.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
