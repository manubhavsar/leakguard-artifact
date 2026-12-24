#!/usr/bin/env python3
"""Phase 4c: re-score LLM clarity under an explicit, uniform context budget.

Why re-score rather than patch the gap. 188 talks carried no usable score, and
they were not a random 188: they were the longest transcripts in the corpus.
llama3's context window is 8{,}192 tokens, and those transcripts exceed it, so
the model was answering about a silently truncated input and returning invented
schemas ("score", "rating") that the parser correctly refused.

That means the original run was *already* truncating -- invisibly, at a point
set by tokenizer behaviour rather than by us, and only for the long tail. An
explicit character budget applied to every talk is therefore not a new
limitation; it replaces an undocumented and uneven one with a documented and
uniform one, and it is what makes 100% coverage attainable.

Budget: 12{,}000 characters, verified to leave headroom for the prompt and
response inside the window. Everything is re-scored under it so no talk is
measured by a different instrument than any other.

Run:  python scripts/phase4_llm_clarity_rescore.py [--runs 1] [--workers 4]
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
LEDGER = PROC / "llm_clarity_capped_raw.jsonl"
MODEL = "llama3:latest"
CHAR_BUDGET = 12_000
ATTEMPTS = 6
_lock = threading.Lock()


def done_pairs() -> set[tuple[str, int]]:
    seen = set()
    if LEDGER.exists():
        with open(LEDGER) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("clarity") is not None:
                    seen.add((r["talk_id"], int(r.get("run", 0))))
    return seen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--budget", type=int, default=CHAR_BUDGET)
    args = ap.parse_args()

    ds = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    ds["clean"] = (ds["transcript"].fillna("")
                   .str.replace(r"\([^)]*\)", " ", regex=True)
                   .str.replace(r"\s+", " ", regex=True).str.strip())
    ds = ds[ds["clean"].str.split().map(len) >= 200]

    have = done_pairs()
    jobs = [(r.talk_id, run, r.clean[:args.budget])
            for r in ds.itertuples() for run in range(args.runs)
            if (r.talk_id, run) not in have]
    truncated = int((ds["clean"].str.len() > args.budget).sum())
    print(f"talks={len(ds)}  runs/talk={args.runs}  budget={args.budget} chars")
    print(f"truncated by the budget: {truncated} "
          f"({100*truncated/len(ds):.1f}%)  queued: {len(jobs)}")
    if not jobs:
        print("nothing to do")
        return 0

    score = make_scorer("ollama", MODEL, args.temperature)
    stats = {"ok": 0, "fail": 0, "calls": 0}

    def work(job) -> None:
        tid, run, text = job
        for k in range(ATTEMPTS):
            rec = {"talk_id": tid, "run": run, "provider": "ollama",
                   "model": MODEL, "char_budget": args.budget, "attempt": k,
                   "at": datetime.now(timezone.utc).isoformat()}
            try:
                out = score(text)
                c, s = parse(out)
                rec.update({"clarity": c, "structure": s,
                            "raw": (out or "")[:300]})
            except Exception as exc:                      # noqa: BLE001
                rec.update({"clarity": None, "structure": None,
                            "error": f"{type(exc).__name__}: {exc}"[:200]})
                c = None
            with _lock:
                stats["calls"] += 1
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
                print(f"  {i}/{len(jobs)}  ok={stats['ok']}  "
                      f"fail={stats['fail']}  calls={stats['calls']}", flush=True)

    print(f"\nscored {stats['ok']}  unrecoverable {stats['fail']}  "
          f"calls {stats['calls']}")
    print(f"ledger: {LEDGER.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
