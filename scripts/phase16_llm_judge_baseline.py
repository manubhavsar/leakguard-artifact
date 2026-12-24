#!/usr/bin/env python3
"""Phase 16: LLM-as-judge baseline -- prompt an LLM to predict engagement
directly, rather than only feeding it features.

Review feedback asked why the paper doesn't compare its trained system to
"just prompting an LLM" for engagement, which is an increasingly standard
baseline. This asks a local LLM (Ollama llama3, no rate limit, ~9s/call) to
classify Low/Medium/High engagement directly from each transcript -- the
same three-class target as the trained system -- on a stratified sample, and
scores it against ground truth under the same accuracy/QWK metrics.

The label is a specific external construct (share of positive-vs-negative
viewer-tag ratings, residualised and tertile-split, see Sec 3) that an LLM
has no way to have learned the exact construction of; this measures whether
an LLM's intuitive notion of "engaging" approximates it, not whether the LLM
"knows" the true rating.

Resume-safe: results append to a JSONL ledger, completed talk_ids are
skipped on restart.

Run:  python scripts/phase16_llm_judge_baseline.py --n 300
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase16"
LEDGER = PROC / "llm_judge_raw.jsonl"
ORD = {"Low": 0, "Medium": 1, "High": 2}

PROMPT = """You are assessing how a general online audience would likely respond \
to a talk, based only on its transcript. Specifically: relative to typical \
conference talks, would viewers who watched a recording of this talk be more \
likely to tag it with POSITIVE affective reactions (e.g. "Inspiring", \
"Fascinating", "Persuasive", "Beautiful") or NEGATIVE/neutral ones (e.g. \
"Longwinded", "Unconvincing", "Confusing", "OK") -- averaged across the whole \
viewing audience, not your own personal opinion of the content.

Classify the talk's likely audience engagement, relative to other talks of this \
kind, as exactly one of: "Low", "Medium", "High".

Judge only from the transcript. Do not use any outside knowledge of the speaker, \
topic fame, or the talk's real-world reception.

Respond with ONLY a JSON object, no other text:
{{"engagement": "Low" | "Medium" | "High"}}

Transcript:
\"\"\"
{transcript}
\"\"\""""


def score(text: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
    kw = dict(model="llama3:latest", temperature=0.0, max_tokens=200,
              messages=[{"role": "user", "content": PROMPT.format(transcript=text)}])
    try:
        r = client.chat.completions.create(response_format={"type": "json_object"}, **kw)
    except Exception:
        r = client.chat.completions.create(**kw)
    return r.choices[0].message.content or ""


def parse(raw: str) -> str | None:
    m = re.search(r'"engagement"\s*:\s*"(Low|Medium|High)"', raw, re.I)
    if m:
        return m.group(1).capitalize()
    for lvl in ("Low", "Medium", "High"):
        if lvl.lower() in raw.lower():
            return lvl
    return None


def done_ids() -> set[str]:
    if not LEDGER.exists():
        return set()
    ids = set()
    for line in LEDGER.read_text().splitlines():
        try:
            ids.add(json.loads(line)["talk_id"])
        except Exception:
            continue
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    d = d.dropna(subset=["engagement_label", "transcript"]).reset_index(drop=True)

    per_class = args.n // 3
    parts = []
    for lvl, g in d.groupby("engagement_label"):
        parts.append(g.sample(min(per_class, len(g)), random_state=args.seed))
    sample = pd.concat(parts, ignore_index=True)
    print(f"stratified sample: {len(sample)} talks "
          f"({dict(sample.engagement_label.value_counts())})")

    already = done_ids()
    print(f"{len(already)} already scored, resuming")
    todo = sample[~sample.talk_id.isin(already)]
    print(f"{len(todo)} to score, ~{len(todo)*9/60:.0f} min at ~9s/call")

    with open(LEDGER, "a") as f:
        for i, row in todo.iterrows():
            t0 = time.time()
            raw = score(row.transcript[:6000])
            pred = parse(raw)
            rec = {"talk_id": row.talk_id, "true_label": row.engagement_label,
                   "pred_label": pred, "raw": raw[:200],
                   "at": datetime.now(timezone.utc).isoformat()}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n_done = len(already) + (todo.index.get_loc(i) + 1)
            print(f"  [{n_done}/{len(sample)}] {row.talk_id[:40]:<40} "
                  f"true={row.engagement_label:<7} pred={pred}  "
                  f"({time.time()-t0:.1f}s)")

    rows = [json.loads(l) for l in LEDGER.read_text().splitlines()]
    rows = [r for r in rows if r["talk_id"] in set(sample.talk_id)]
    valid = [r for r in rows if r["pred_label"] in ORD]
    print(f"\n{len(valid)}/{len(rows)} parsed to a valid label")

    y_true = [r["true_label"] for r in valid]
    y_pred = [r["pred_label"] for r in valid]
    yo = [ORD[v] for v in y_true]
    po = [ORD[v] for v in y_pred]
    acc = accuracy_score(y_true, y_pred)
    qwk = cohen_kappa_score(yo, po, weights="quadratic")
    f1 = f1_score(y_true, y_pred, average="macro")
    majority = max(pd.Series(y_true).value_counts(normalize=True))

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_sampled": len(sample), "n_scored": len(rows), "n_valid": len(valid),
        "model": "ollama:llama3:latest", "temperature": 0.0,
        "majority_baseline": round(float(majority), 4),
        "accuracy": round(float(acc), 4),
        "qwk": round(float(qwk), 4),
        "f1_macro": round(float(f1), 4),
        "confusion": pd.crosstab(pd.Series(y_true, name="true"),
                                 pd.Series(y_pred, name="pred")).to_dict(),
    }
    print(json.dumps({k: v for k, v in result.items() if k != "confusion"}, indent=2))
    (OUT / "llm_judge_baseline.json").write_text(json.dumps(result, indent=2))
    print(f"\nwrote {(OUT / 'llm_judge_baseline.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
