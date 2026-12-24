#!/usr/bin/env python3
"""Phase 10: measure how often the coaching LLM leaves its evidence.

The coaching layer derives every factual claim by rule from feature percentiles
and gives the LLM only those claims to phrase. That design is only worth
anything if we check it, so this runs the generator over a sample of real talks
and counts two failure modes:

  unsupported numbers  a figure appears in the prose that was not in the facts
  level contradiction  the narrative states an engagement level different from
                       the model's prediction

Both are detectable precisely BECAUSE the claims are rule-derived. A free-form
coaching system has nothing to check against, which is the argument for the
design rather than a nice-to-have on top of it.

Output is a rate, reportable in the paper, plus every failing example so the
failures can be read rather than summarised.

Run:  python scripts/phase10_coaching_audit.py [--n 40]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from datetime import datetime, timezone

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase10"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--provider", default="ollama")
    ap.add_argument("--model", default="llama3:latest")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    from coaching import Coach
    coach = Coach()
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    m = d.merge(tf, on="talk_id").dropna(subset=["engagement_label"])
    sample = m.sample(min(args.n, len(m)), random_state=42)

    rows, failures = [], []
    for i, (_, r) in enumerate(sample.iterrows(), 1):
        rep = coach.report(r.to_dict(), r.engagement_label,
                           provider=args.provider, model=args.model)
        v = rep["verification"]
        rows.append({
            "talk_id": r.talk_id, "level": r.engagement_label,
            "generated": bool(rep["narrative"]),
            "checked": v.get("checked", False),
            "n_unsupported": v.get("n_unsupported", 0),
            "level_consistent": v.get("engagement_level_consistent", True),
            "passes": v.get("passes", False),
        })
        if v.get("checked") and not v.get("passes"):
            failures.append({"talk_id": r.talk_id, "level": r.engagement_label,
                             "unsupported": v.get("unsupported_numbers"),
                             "level_consistent": v.get("engagement_level_consistent"),
                             "narrative": rep["narrative"]})
        if i % 10 == 0:
            print(f"  [{i}/{len(sample)}]", flush=True)

    df = pd.DataFrame(rows)
    ok = df[df.checked]
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": f"{args.provider}:{args.model}",
        "n_sampled": int(len(df)),
        "n_generated": int(df.generated.sum()),
        "n_checked": int(len(ok)),
        "pass_rate": round(float(ok.passes.mean()), 4) if len(ok) else None,
        "unsupported_number_rate": round(float((ok.n_unsupported > 0).mean()), 4) if len(ok) else None,
        "level_contradiction_rate": round(float((~ok.level_consistent).mean()), 4) if len(ok) else None,
        "mean_unsupported_per_narrative": round(float(ok.n_unsupported.mean()), 3) if len(ok) else None,
        "note": ("Failures are detectable only because every claim is "
                 "rule-derived from a percentile. A free-form coaching system "
                 "offers nothing to verify against."),
    }
    (OUT / "coaching_audit.json").write_text(json.dumps(report, indent=2))
    (OUT / "coaching_failures.json").write_text(json.dumps(failures, indent=2))
    df.to_csv(OUT / "coaching_audit.csv", index=False)

    print("\n--- coaching grounding audit ---")
    for k in ("n_sampled", "n_generated", "n_checked", "pass_rate",
              "unsupported_number_rate", "level_contradiction_rate",
              "mean_unsupported_per_narrative"):
        print(f"  {k:<32} {report[k]}")
    if failures:
        print(f"\n  example failure ({failures[0]['talk_id']}):")
        print(f"    unsupported numbers: {failures[0]['unsupported']}")
        print(f"    {failures[0]['narrative'][:220]}...")
    print(f"\nwrote {(OUT/'coaching_audit.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
