#!/usr/bin/env python3
"""Phase 4: LLM-scored clarity and structure as measured features.

Follows Segal, Lary, Schmaelzle & Ben-Zion (2026), "Computational Analysis of
Speech Clarity Predicts Audience Engagement in TED Talks" (arXiv:2604.04583),
who scored 1,239 TED transcripts across 50 independent LLM runs on clarity of
explanation and structural organisation, and found clarity predicted YouTube
engagement (beta .339 for likes) and, importantly, OUTPERFORMED traditional
readability metrics.

That last point is why this exists: our feature set already carries six classical
readability measures (Flesch, Flesch-Kincaid, Fog, SMOG, ARI, difficult-word
rate). If an LLM-derived clarity score beats them here too, that replicates a
published finding on a different label and adds a genuinely stronger feature.

The LLM is used as a MEASUREMENT INSTRUMENT, not a text generator. That distinction
is what makes it defensible: a single LLM score is noisy, so we take repeated
independent runs and report inter-run reliability, exactly as the source paper
does. A score we cannot show to be reliable does not enter the model.

Two modes:
  --mode full         one (or --runs N) scoring pass over every talk
  --mode reliability  many runs over a small sample, to estimate reliability

Both are resume-safe: results append to a JSONL ledger and completed
(talk_id, run) pairs are skipped, so a run interrupted by a daily quota can be
restarted tomorrow.

Three providers, because cross-model agreement is itself evidence. Segal et al.
validated across ChatGPT, Gemini and Claude; we do the same with what is free:

  gemini  Gemini 3.5 Flash-Lite. 15 RPM, ~1000/day. Frontier API model, closest
          to the source paper's setup.
  groq    gpt-oss-120b / llama-3.3-70b. TOKEN-limited (8-12k TPM), which with
          ~2.7k-token transcripts means only 3-4 calls/min -- fine for a
          cross-model subset, impractical for volume.
  ollama  Local. No quota, no cost, and reproducible from fixed weights, which
          matters: gemini-2.5-flash-lite was retired mid-development. Use this
          for the high-run-count reliability study.

Credentials come from the environment or a .env file at the repo root (.env is
gitignored). Never hard-coded, never committed. Gemini limits are per Google
Cloud PROJECT, not per key, so extra keys on one project share one quota.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import re
import sys
import time
from datetime import datetime, timezone

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase4"
LEDGER = PROC / "llm_clarity_raw.jsonl"

# gemini-2.5-flash-lite was retired for new keys; 3.5-flash-lite is the
# current cheap/fast tier. Pinned rather than "-latest" so the paper can
# name the exact model that produced the scores.
# Per-provider defaults: (model, requests-per-minute, daily cap).
# RPM figures are measured from the providers' own rate-limit headers, not
# guessed -- see docs/PHASE4.md.
# Per-provider defaults: (model, requests-per-minute, per-run cap).
# MEASURED, not assumed. The important correction: every hosted free tier here
# is TOKEN-limited, and our prompts carry a whole ~2.7k-token transcript, so
# request-count quotas are never the binding constraint.
#   gemini  exhausted after 91 calls (~255k tokens) while short prompts still
#           succeeded -> a token/day ceiling, i.e. ~90 long-prompt calls/day.
#   groq    8-12k tokens/min -> 3-4.5 calls/min, ~1000 requests/day.
#   ollama  local, no quota at all. 8.9 s/call measured on distinct transcripts.
# Consequence: local is the only viable source of high-run-count volume, and the
# hosted models are best spent on cross-model agreement over a shared subset.
PROVIDERS = {
    "gemini": {"model": "gemini-3.5-flash-lite", "rpm": 15, "cap": 85},
    "groq": {"model": "openai/gpt-oss-120b", "rpm": 3.5, "cap": 950},
    # llama3 measured 7.1 calls/min at 9/10 parse once the token budget was
    # raised. qwen3:8b is a thinking model: 1.7/min and it needs a large budget
    # just to emit anything, so it is not worth the slowdown here.
    "ollama": {"model": "llama3:latest", "rpm": 0, "cap": 1_000_000},
}

# Adapted from the TED-version prompt in Segal et al. (2026). Kept close to the
# source so a replication claim is meaningful; the JSON contract is ours, to make
# parsing deterministic rather than scraping prose.
PROMPT = """You will serve as an expert in evaluating TED lectures. Assess the \
quality of a TED lecture based on the following two criteria:

1. Clarity of Explanation (1-10): how understandable and accessible the \
explanation is to a general audience.
2. Lecture Structure and Logical Flow (1-10): how well organised and logically \
sequenced the talk is.

Evaluate based on a transcript where only the lecturer's speech is transcribed. \
Judge only the language. Do not consider topic popularity, speaker fame, or how \
successful you believe the talk was.

Respond with ONLY a JSON object, no other text:
{{"clarity": <int 1-10>, "structure": <int 1-10>}}

Transcript:
\"\"\"
{transcript}
\"\"\""""


def load_key(name: str) -> str:
    if os.environ.get(name):
        return os.environ[name]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line.startswith(f"{name}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit(
        f"No {name}. Add it to .env at the repo root (gitignored):\n"
        f"  echo '{name}=your_key' >> .env\n"
        "Never hard-code it and never paste it into chat.")


def make_scorer(provider: str, model: str, temperature: float):
    """Return score(transcript) -> raw text. One shape for three backends."""
    if provider == "gemini":
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=load_key("GEMINI_API_KEY"))
        # 2048, not 512: reasoning-style models spend output tokens thinking
        # before emitting JSON. At 512 qwen3:8b returned EMPTY content with
        # finish_reason=length, and llama3's parse rate fell from 9/10 to 4/6.
        cfg = types.GenerateContentConfig(temperature=temperature,
                                          max_output_tokens=2048)

        def score(text: str) -> str:
            r = client.models.generate_content(
                model=model, contents=PROMPT.format(transcript=text), config=cfg)
            return r.text or ""
        return score

    # groq and ollama are both OpenAI-compatible, so one path serves both
    from openai import OpenAI
    if provider == "groq":
        client = OpenAI(api_key=load_key("GROQ_API_KEY"),
                        base_url="https://api.groq.com/openai/v1")
    else:
        client = OpenAI(api_key="ollama",
                        base_url="http://localhost:11434/v1")

    def score(text: str) -> str:
        # JSON mode: smaller open models drift off the output contract without
        # it (llama3:8b failed to emit parseable JSON on 2 of 6 sample calls).
        kw = dict(model=model, temperature=temperature, max_tokens=2048,
                  messages=[{"role": "user",
                             "content": PROMPT.format(transcript=text)}])
        try:
            r = client.chat.completions.create(
                response_format={"type": "json_object"}, **kw)
        except Exception:
            r = client.chat.completions.create(**kw)   # provider lacks JSON mode
        return r.choices[0].message.content or ""
    return score


def done_pairs(model: str) -> set[tuple[str, int]]:
    """Completed (talk, run) for THIS model. Cross-model runs must not collide."""
    if not LEDGER.exists():
        return set()
    seen = set()
    for line in LEDGER.read_text().splitlines():
        try:
            r = json.loads(line)
            if r.get("clarity") is not None and r.get("model") == model:
                seen.add((r["talk_id"], int(r["run"])))
        except Exception:
            continue
    return seen


def parse(text: str) -> tuple[int | None, int | None]:
    """Pull the two scores out of a reply.

    Tolerant of code fences and of near-miss key spellings, because smaller
    models drift: llama3:8b produced "structre" and malformed objects on a
    third of sample calls. Tolerance has a limit -- a reply that does not
    carry both scores returns (None, None) and is logged as a failure rather
    than guessed at. The per-model failure rate is itself a measure of whether
    that model is a usable instrument.
    """
    body = (text or "").replace("```json", " ").replace("```", " ")
    m = re.search(r"\{.*\}", body, re.S)
    if m:
        try:
            d = {str(k).lower(): v for k, v in json.loads(m.group(0)).items()}
            def pick(*names):
                for n in names:
                    if n in d:
                        return d[n]
                for k, v in d.items():          # prefix match for typos
                    if any(k.startswith(n[:6]) for n in names):
                        return v
                return None
            c, s = pick("clarity"), pick("structure", "struct")
            c, s = int(c), int(s)
            if 1 <= c <= 10 and 1 <= s <= 10:
                return c, s
        except Exception:
            pass
    # last resort: two labelled integers anywhere in the text
    kv = dict(re.findall(r'"?(clarity|structure|structre)"?\s*[:=]\s*(\d{1,2})',
                         body, re.I))
    try:
        c = int(kv["clarity"])
        s = int(next(v for k, v in kv.items() if k.lower().startswith("struct")))
        if 1 <= c <= 10 and 1 <= s <= 10:
            return c, s
    except Exception:
        pass
    return None, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "reliability"], default="full")
    ap.add_argument("--runs", type=int, default=1,
                    help="runs per talk (full mode)")
    ap.add_argument("--sample", type=int, default=100,
                    help="talks in the reliability sample")
    ap.add_argument("--reliability-runs", type=int, default=20)
    ap.add_argument("--provider", choices=sorted(PROVIDERS), default="gemini")
    ap.add_argument("--model", default=None,
                    help="defaults to the provider's configured model")
    ap.add_argument("--max-requests", type=int, default=None,
                    help="stop after this many calls so the daily quota holds")
    ap.add_argument("--rpm", type=float, default=None,
                    help="override requests/min pacing (0 = unlimited)")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="non-zero on purpose: independent runs need variation "
                         "for the reliability estimate to mean anything")
    args = ap.parse_args()
    prov = PROVIDERS[args.provider]
    model = args.model or prov["model"]
    rpm = prov["rpm"] if args.rpm is None else args.rpm
    cap = args.max_requests if args.max_requests is not None else prov["cap"]

    OUT.mkdir(parents=True, exist_ok=True)
    PROC.mkdir(parents=True, exist_ok=True)

    ds = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    ds["clean"] = (ds["transcript"].fillna("")
                   .str.replace(r"\([^)]*\)", " ", regex=True)
                   .str.replace(r"\s+", " ", regex=True).str.strip())
    ds = ds[ds["clean"].str.split().map(len) >= 200]

    if args.mode == "reliability":
        rng = random.Random(42)
        ids = sorted(ds["talk_id"])
        pick = set(rng.sample(ids, min(args.sample, len(ids))))
        work = ds[ds["talk_id"].isin(pick)]
        n_runs = args.reliability_runs
    else:
        work = ds
        n_runs = args.runs

    jobs = [(r.talk_id, run, r.clean)
            for r in work.itertuples() for run in range(n_runs)]
    already = done_pairs(model)
    jobs = [j for j in jobs if (j[0], j[1]) not in already]
    random.Random(0).shuffle(jobs)   # spread runs across talks if quota bites
    jobs = jobs[:cap]

    print(f"mode={args.mode}  provider={args.provider}  model={model}  "
          f"talks={len(work)}  runs/talk={n_runs}  rpm={rpm or 'unlimited'}")
    print(f"already done: {len(already)} calls   queued now: {len(jobs)}")
    if not jobs:
        print("nothing to do -- all requested runs already in the ledger")
        return 0

    score = make_scorer(args.provider, model, args.temperature)
    interval = 0.0 if not rpm else 60.0 / rpm
    ok = fail = 0
    t_last = 0.0
    with open(LEDGER, "a") as fh:
        for i, (tid, run, text) in enumerate(jobs, 1):
            wait = interval - (time.time() - t_last)
            if wait > 0:
                time.sleep(wait)
            t_last = time.time()
            rec = {"talk_id": tid, "run": run, "provider": args.provider,
                   "model": model, "at": datetime.now(timezone.utc).isoformat()}
            try:
                out = score(text[:120_000])
                c, s = parse(out)
                rec.update({"clarity": c, "structure": s, "raw": out[:300]})
                ok += c is not None
                fail += c is None
            except Exception as exc:  # noqa: BLE001 - log, never fabricate
                rec.update({"clarity": None, "structure": None,
                            "error": f"{type(exc).__name__}: {exc}"[:300]})
                fail += 1
                if any(k in str(exc) for k in
                       ("RESOURCE_EXHAUSTED", "429", "rate_limit")):
                    fh.write(json.dumps(rec) + "\n")
                    print(f"\nquota reached after {i} calls -- rerun tomorrow, "
                          "completed work is kept")
                    break
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if i % 25 == 0 or i == len(jobs):
                print(f"  [{i:>4}/{len(jobs)}] ok={ok} fail={fail}", flush=True)

    print(f"\nscored ok: {ok}   failed: {fail}")
    print(f"ledger: {LEDGER.relative_to(ROOT)}")
    print("run scripts/phase4_llm_clarity_aggregate.py to build features "
          "and the reliability report")
    return 0


if __name__ == "__main__":
    sys.exit(main())
