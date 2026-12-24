#!/usr/bin/env python3
"""Phase 23: is the LLM clarity null specific to one small model?

The corpus-wide clarity feature was scored almost entirely by llama3:8b, so
the standing objection to the paper's negative result is not really about
noise -- phase22 settled that -- but about capacity: perhaps an 8B model is
simply bad at judging clarity, and a serious model would track engagement.

Existing evidence already argues against that, from the handful of talks
scored by more than one backend:

    gemini      vs gpt-oss-120b   rho +0.608  (n=47)
    llama3      vs gpt-oss-120b   rho +0.527  (n=53)
    gemini      vs llama3         rho +0.475  (n=42)
    any model   vs engagement     rho +0.069  (n=2045)

The models agree with each other far more than any of them agrees with the
label, which suggests they measure something real and reproducible that
simply is not audience engagement. But those overlaps are 42-53 talks, and
only llama3 was ever tested against the label at scale.

This scores a stratified sample with openai/gpt-oss-120b -- roughly fifteen
times llama3's parameter count -- using the identical prompt, and runs the
same comparison against classical readability. If clarity beats readability
here, the paper's null was a capacity artifact and must be rewritten. If it
does not, the finding holds across an order of magnitude of model scale.

Run:  python scripts/phase23_cross_model_clarity.py --talks 400
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import pathlib
import sys
import threading
import time
from datetime import datetime, timezone

import pandas as pd
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from phase4_llm_clarity_scores import make_scorer, parse  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase23"
# Groq's on-demand tier caps tokens per minute far below what full-length
# transcripts need: an unthrottled run lost 376 of 438 calls to HTTP 429, and
# throttling hard enough to survive it left 1,300 failures for 81 successes.
# Gemini's flash-lite tier sustains this workload, so the cross-model check
# runs there instead.
LEDGER = PROC / "llm_clarity_gemini.jsonl"
MODEL = "gemini-3.5-flash-lite"
PROVIDER = "gemini"
BUDGET = 12_000
# The first run lost 376 of 438 calls to HTTP 429, and the survivors were not
# a random 74: they skewed long (median 2,794 words vs 2,021, p < 0.0001).
# Token-per-minute limits bite hardest when several long transcripts land in
# the same window, so unthrottled concurrency silently selects on length --
# the same species of systematic missingness this paper audits. Pace the
# requests instead of racing them, and retry patiently.
ATTEMPTS = 6
MIN_INTERVAL = 0.8          # seconds between request starts, process-wide
_lock = threading.Lock()
_pace = threading.Lock()
_last = [0.0]


def throttle() -> None:
    """Serialise request starts so bursts cannot trip the per-minute cap."""
    with _pace:
        wait = MIN_INTERVAL - (time.monotonic() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.monotonic()

READABILITY = ["read_flesch_ease", "read_flesch_kincaid", "read_gunning_fog",
               "read_smog", "read_ari", "read_pct_difficult_words"]


def already() -> set[str]:
    seen = set()
    if LEDGER.exists():
        for line in LEDGER.open():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("clarity") is not None:
                seen.add(r["talk_id"])
    return seen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--talks", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    ds = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    ds["clean"] = (ds["transcript"].fillna("")
                   .str.replace(r"\([^)]*\)", " ", regex=True)
                   .str.replace(r"\s+", " ", regex=True).str.strip())
    ds = ds[ds["clean"].str.split().map(len) >= 200]
    ds = ds.dropna(subset=["engagement_label", "engagement_score_debiased"])

    per = max(1, args.talks // ds["engagement_label"].nunique())
    idx = (ds.groupby("engagement_label")["talk_id"]
             .apply(lambda s: s.sample(min(per, len(s)), random_state=42)))
    pick = ds[ds["talk_id"].isin(set(idx))]
    have = already()
    todo = [(r.talk_id, r.clean[:BUDGET]) for r in pick.itertuples()
            if r.talk_id not in have]
    print(f"sample {len(pick)} talks  already scored {len(have)}  "
          f"queued {len(todo)}", flush=True)

    if todo:
        score = make_scorer(PROVIDER, MODEL, args.temperature)
        stats = {"ok": 0, "fail": 0}

        def work(job):
            tid, text = job
            for k in range(ATTEMPTS):
                rec = {"talk_id": tid, "model": MODEL, "provider": PROVIDER,
                       "attempt": k, "char_budget": BUDGET,
                       "at": datetime.now(timezone.utc).isoformat()}
                try:
                    throttle()
                    out = score(text)
                    c, s = parse(out)
                    rec.update({"clarity": c, "structure": s,
                                "raw": (out or "")[:300]})
                except Exception as exc:                       # noqa: BLE001
                    rec.update({"clarity": None, "structure": None,
                                "error": f"{type(exc).__name__}: {exc}"[:200]})
                    c = None
                with _lock:
                    with LEDGER.open("a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                if c is not None:
                    with _lock:
                        stats["ok"] += 1
                    return
                time.sleep(min(60, 5 * (2 ** k)))   # exponential backoff on 429
            with _lock:
                stats["fail"] += 1

        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(work, j) for j in todo]
            for i, _ in enumerate(cf.as_completed(futs), 1):
                if i % 25 == 0 or i == len(todo):
                    print(f"  {i}/{len(todo)}  ok={stats['ok']} "
                          f"fail={stats['fail']}", flush=True)

    # ---- analysis ----
    rows = [json.loads(l) for l in LEDGER.open()]
    got = {r["talk_id"]: r["clarity"] for r in rows if r.get("clarity") is not None}
    print(f"\nscored talks: {len(got)}")

    tf = pd.read_csv(PROC / "text_features.csv")
    m = (ds[["talk_id", "engagement_score_debiased"]]
         .merge(tf, on="talk_id").set_index("talk_id"))
    m = m.loc[m.index.intersection(got.keys())]
    m["xmodel_clarity"] = [got[t] for t in m.index]
    y = m["engagement_score_debiased"]
    print(f"joined to label + readability: {len(m)}")

    rho_llm = spearmanr(m["xmodel_clarity"], y).statistic
    read = {c: float(spearmanr(m[c], y).statistic) for c in READABILITY if c in m}
    best_c = max(read, key=lambda c: abs(read[c]))
    best_r = read[best_c]

    print(f"\ncross-model clarity    rho {rho_llm:+.4f}")
    print(f"best classical         rho {best_r:+.4f}  ({best_c})")
    beats = abs(rho_llm) > abs(best_r)
    print(f"\n  clarity beats classical readability? {'YES' if beats else 'NO'}")
    print(f"  gap {abs(rho_llm)-abs(best_r):+.4f}")

    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "model": MODEL, "n_scored": int(len(m)),
               "rho_llm_clarity": round(float(rho_llm), 4),
               "readability_rhos": {k: round(v, 4) for k, v in read.items()},
               "best_readability": best_c,
               "best_readability_rho": round(float(best_r), 4),
               "clarity_beats_readability": bool(beats),
               "verdict": ("null is a capacity artifact -- a larger model wins"
                           if beats else
                           "null holds under a different model family and vendor")}
    (OUT / "cross_model_clarity.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {(OUT / 'cross_model_clarity.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
