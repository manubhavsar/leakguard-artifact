#!/usr/bin/env python3
"""Phase 4d: raise LLM-score reliability from one draw per talk to many.

The clarity feature is measured once per talk at temperature 1.0, which the
15-run sub-study prices at Cronbach's alpha = 0.335 -- about two thirds noise.
The paper's LLM finding is a *negative* result, so the obvious objection is
that no effect was found because the instrument was too blunt to find one.
Disattenuation answers that statistically (rho 0.060 -> 0.104, still below
classical readability's 0.292); measuring it properly answers it directly.

Full multi-run coverage is not affordable: at ~57 s per call on a 12k-char
transcript, eight runs across 2,047 talks is roughly 56 hours. So this scores
a stratified subset to eight runs instead, which is enough to re-run the
correlation on reliably-measured scores and see whether the null survives.
The comparison that matters is within this same subset: one run versus eight,
same talks, so the only thing that changes is measurement precision.

Run:  python scripts/phase4_llm_clarity_reliability.py --talks 360 --runs 8
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import pathlib
import sys
import threading
from datetime import datetime, timezone

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from phase4_llm_clarity_scores import make_scorer, parse  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
LEDGER = PROC / "llm_clarity_multirun.jsonl"
MODEL = "llama3:latest"
BUDGET = 12_000          # same context-safe cap the backfill established
ATTEMPTS = 4
_lock = threading.Lock()


def done() -> set[tuple[str, int]]:
    seen = set()
    if LEDGER.exists():
        with open(LEDGER) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("clarity") is not None:
                    seen.add((r["talk_id"], int(r["run"])))
    return seen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--talks", type=int, default=360)
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()

    ds = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    ds["clean"] = (ds["transcript"].fillna("")
                   .str.replace(r"\([^)]*\)", " ", regex=True)
                   .str.replace(r"\s+", " ", regex=True).str.strip())
    ds = ds[ds["clean"].str.split().map(len) >= 200]
    ds = ds.dropna(subset=["engagement_label"])

    # stratify by label so the subset can support a correlation, not just a
    # reliability number
    per = max(1, args.talks // ds["engagement_label"].nunique())
    idx = (ds.groupby("engagement_label")["talk_id"]
             .apply(lambda s: s.sample(min(per, len(s)), random_state=42)))
    pick = ds[ds["talk_id"].isin(set(idx))]
    print(f"subset: {len(pick)} talks  "
          f"({dict(pick['engagement_label'].value_counts())})")

    have = done()
    jobs = [(r.talk_id, run, r.clean[:BUDGET])
            for r in pick.itertuples() for run in range(args.runs)
            if (r.talk_id, run) not in have]
    print(f"runs/talk={args.runs}  already done={len(have)}  queued={len(jobs)}")
    est_h = len(jobs) * 57 / max(1, args.workers) / 3600
    print(f"rough ETA at ~57 s/call, {args.workers} workers: {est_h:.1f} h")
    if not jobs:
        print("nothing to do")
        return 0

    score = make_scorer("ollama", MODEL, args.temperature)
    stats = {"ok": 0, "fail": 0}

    def work(job) -> None:
        tid, run, text = job
        for k in range(ATTEMPTS):
            rec = {"talk_id": tid, "run": run, "provider": "ollama",
                   "model": MODEL, "char_budget": BUDGET, "attempt": k,
                   "at": datetime.now(timezone.utc).isoformat()}
            try:
                out = score(text)
                c, s = parse(out)
                rec.update({"clarity": c, "structure": s,
                            "raw": (out or "")[:300]})
            except Exception as exc:                       # noqa: BLE001
                rec.update({"clarity": None, "structure": None,
                            "error": f"{type(exc).__name__}: {exc}"[:200]})
                c = None
            with _lock:
                with open(LEDGER, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            if c is not None:
                with _lock:
                    stats["ok"] += 1
                return
        with _lock:
            stats["fail"] += 1

    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, j) for j in jobs]
        for i, _ in enumerate(cf.as_completed(futs), 1):
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  ok={stats['ok']} fail={stats['fail']}",
                      flush=True)

    print(f"\ndone: {stats['ok']} scored, {stats['fail']} unrecoverable")
    print(f"ledger: {LEDGER.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
