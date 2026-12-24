#!/usr/bin/env python3
"""Phase 4b: close the LLM-scoring coverage gap by retrying, not by relaxing.

188 talks carried no usable clarity score. Inspecting the ledger shows why:
llama3 returned well-formed JSON with an invented schema -- "score", "rating",
"Quality of the Lecture" -- instead of the requested clarity/structure keys.
The parser rejected these, correctly: mapping an unrequested "rating" field
onto "clarity" would silently substitute a different construct.

The fix is a retry policy, not a looser parser and not a different prompt.
Same prompt, same model, same temperature, so the measuring instrument is
unchanged; failures simply get more draws. At temperature 1.0 a re-draw
usually lands on the requested schema. Talks that still fail after the
attempt budget stay missing and stay reported as missing.

Run:  python scripts/phase4_llm_clarity_backfill.py [--attempts 6]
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
from phase4_llm_clarity_scores import PROMPT, make_scorer, parse  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
LEDGER = PROC / "llm_clarity_raw.jsonl"
MODEL = "llama3:latest"
_lock = threading.Lock()


def scored_talks() -> set[str]:
    """Talk ids that already carry at least one parseable score."""
    ok = set()
    if LEDGER.exists():
        with open(LEDGER) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("clarity") is not None and r.get("structure") is not None:
                    ok.add(r["talk_id"])
    return ok


def next_run_index() -> dict[str, int]:
    """Highest run index seen per talk, so retries do not collide."""
    hi: dict[str, int] = {}
    if LEDGER.exists():
        with open(LEDGER) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                t = r.get("talk_id")
                if t is not None:
                    hi[t] = max(hi.get(t, -1), int(r.get("run", 0)))
    return hi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempts", type=int, default=6,
                    help="max additional draws per unscored talk")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="unchanged from the main run on purpose: the "
                         "instrument must stay identical")
    ap.add_argument("--budget", type=int, default=12_000,
                    help="character cap. The unscored talks are the longest "
                         "ones: they exceed llama3's 8,192-token window, so "
                         "the model was answering about silently truncated "
                         "input and emitting invented schemas. Capping "
                         "explicitly is what makes them scoreable at all.")
    args = ap.parse_args()

    ds = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    ds["clean"] = (ds["transcript"].fillna("")
                   .str.replace(r"\([^)]*\)", " ", regex=True)
                   .str.replace(r"\s+", " ", regex=True).str.strip())
    ds = ds[ds["clean"].str.split().map(len) >= 200]

    have = scored_talks()
    todo = ds[~ds["talk_id"].isin(have)]
    print(f"talks needing a score: {len(todo)} (of {len(ds)})")
    if todo.empty:
        print("nothing to do -- full coverage already")
        return 0

    runs = next_run_index()
    score = make_scorer("ollama", MODEL, args.temperature)
    got = threading.Event()
    stats = {"recovered": 0, "still_failing": 0, "calls": 0}

    def work(row) -> None:
        tid, text = row.talk_id, row.clean
        base = runs.get(tid, 0) + 1
        for k in range(args.attempts):
            rec = {"talk_id": tid, "run": base + k, "provider": "ollama",
                   "model": MODEL, "at": datetime.now(timezone.utc).isoformat(),
                   "backfill": True, "char_budget": args.budget}
            try:
                out = score(text[:args.budget])
                c, s = parse(out)
                rec.update({"clarity": c, "structure": s, "raw": (out or "")[:300]})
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
                    stats["recovered"] += 1
                return
        with _lock:
            stats["still_failing"] += 1

    rows = list(todo.itertuples())
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, r) for r in rows]
        for i, _ in enumerate(cf.as_completed(futs), 1):
            if i % 20 == 0 or i == len(rows):
                print(f"  {i}/{len(rows)} talks  recovered={stats['recovered']}  "
                      f"still failing={stats['still_failing']}  "
                      f"calls={stats['calls']}", flush=True)

    print(f"\nrecovered {stats['recovered']} of {len(rows)} talks "
          f"in {stats['calls']} calls")
    print(f"still unscored after {args.attempts} attempts: "
          f"{stats['still_failing']}")
    print("re-run scripts/phase4_llm_clarity_aggregate.py to refresh features")
    return 0


if __name__ == "__main__":
    sys.exit(main())
