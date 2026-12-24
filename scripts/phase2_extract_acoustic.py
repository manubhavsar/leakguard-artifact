#!/usr/bin/env python3
"""Phase 2: extract acoustic features from TED-LIUM 3.

Runs locally or on Kaggle unmodified — it detects /kaggle/working and reads
Kaggle Secrets when present. Local unattended is the path actually taken; see
docs/DECISIONS.md D1a for why, and PHASE2_KAGGLE.md for the cloud fallback.

Extraction is bandwidth-bound, not compute-bound: measured 446 s to download one
parquet file against 23 s to featurise it, a 19:1 ratio. Downloads are therefore
overlapped PREFETCH-wide with extraction, which took the full job from ~13 h
sequential to ~3 h.

Design constraints this script obeys (D2):
  * Stream and discard. One parquet file is held at a time; audio is never kept.
    Peak disk stays near 1 GB against a 52.7 GB corpus.
  * Extract a SUPERSET in one pass. A second pass costs another full download,
    so we take all 88 eGeMAPSv02 functionals rather than a hand-picked subset.
  * Keep PER-SEGMENT rows, not talk-level aggregates, so any aggregation can be
    recomputed offline without touching the audio again.
  * Resume safely. One output shard per input file; completed shards are skipped,
    so a session that hits the 12 h wall can be restarted.

Feature set: eGeMAPSv02 Functionals (Eyben et al., 2016), the standard minimal
parameter set for voice research — citable, and it covers pitch, loudness,
formants, jitter/shimmer, HNR and spectral balance.

Credentials: resolved from Kaggle Secrets, then HF_TOKEN, then the token stored
by `hf auth login`. Never a literal, never written into this repo (D3).

Measured cost (openSMILE throughput benchmarked locally on a 6.1 s segment, the
TED-LIUM mean; see docs/PHASE2_KAGGLE.md):
  * 78 ms per segment warm  ->  270,323 segments = 5.9 core-hours
  * ~1.5 h on 4 Kaggle cores, plus ~15-30 min of downloading
  * comfortably inside one 12 h session
The first call costs ~410 ms because openSMILE initialises lazily; that is paid
once per worker process, not per segment.

Smoke-test first:  LIMIT_FILES=1 confirms the audio decode against real parquet
before committing to the full job. That smoke test passed: 2,555 segments,
0 errors, 24 talks, 4.37 h of audio.
"""
from __future__ import annotations

import io
import json
import os
import pathlib
import sys
import time
from concurrent.futures import (ProcessPoolExecutor, ThreadPoolExecutor,
                                as_completed)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

# ----------------------------------------------------------------- config ----
DATASET = "sanchit-gandhi/tedlium-data"
REVISION = "refs%2Fconvert%2Fparquet"
SPLITS = ["train", "validation", "test"]

_ON_KAGGLE = pathlib.Path("/kaggle/working").exists()
OUTDIR = pathlib.Path(os.environ.get(
    "PHASE2_OUT",
    "/kaggle/working/acoustic" if _ON_KAGGLE
    else str(pathlib.Path(__file__).resolve().parents[1] / "data" / "acoustic")))
LIMIT_FILES = int(os.environ.get("LIMIT_FILES", "0"))  # 0 = all; 2 = smoke test
N_PROCS = int(os.environ.get("N_PROCS", str(max(1, (os.cpu_count() or 4)))))
PREFETCH = int(os.environ.get("PREFETCH", "5"))  # concurrent downloads
TARGET_SR = 16_000
META_COLS = {"segment_id", "talk_id", "duration_sec", "sample_rate",
             "n_words", "words_per_sec", "error", "split"}

_smile = None  # one openSMILE instance per worker process


def get_smile():
    global _smile
    if _smile is None:
        import opensmile
        _smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
            num_workers=1,
        )
    return _smile


def get_token() -> str | None:
    """Kaggle Secrets, then env, then the token stored by `hf auth login`.

    Returns None to let huggingface_hub resolve its own stored credential.
    Never a literal, never written to this repo.
    """
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        pass
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    from huggingface_hub import get_token as _stored
    if _stored():
        return None  # HfFileSystem() picks the stored token up itself
    raise SystemExit(
        "No HF credential. Run `hf auth login` in a terminal, or export "
        "HF_TOKEN, or on Kaggle add a secret named HF_TOKEN. Never hard-code it.")


def decode(audio_cell) -> tuple[np.ndarray, int]:
    """HF audio columns arrive as {'bytes': ..., 'path': ...}."""
    raw = audio_cell["bytes"] if isinstance(audio_cell, dict) else audio_cell
    sig, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if sig.ndim > 1:
        sig = sig.mean(axis=1)
    return sig, sr


def one_segment(args) -> dict | None:
    """Features for a single segment. Returns None if the audio is unusable."""
    audio_cell, seg_id, talk_id, text = args
    try:
        sig, sr = decode(audio_cell)
        dur = len(sig) / sr
        if dur < 0.25:            # too short for stable functionals
            return None
        feats = get_smile().process_signal(sig, sr)
        row = {c: float(v) for c, v in zip(feats.columns, feats.values[0])}
    except Exception as exc:  # noqa: BLE001 - record, never silently drop
        return {"segment_id": seg_id, "talk_id": talk_id, "error": str(exc)[:200]}

    n_words = len(str(text).split())
    row.update({
        "segment_id": seg_id,
        "talk_id": talk_id,
        "duration_sec": dur,
        "sample_rate": sr,
        "n_words": n_words,
        # kept raw so pacing can be defined offline rather than baked in here
        "words_per_sec": n_words / dur if dur > 0 else np.nan,
        "error": None,
    })
    return row


def fetch(fs, path: str) -> tuple[list, list, list, list, float]:
    """Download + decode one parquet file's columns. Runs in a prefetch thread."""
    t0 = time.time()
    with fs.open(path, "rb") as fh:
        tbl = pq.ParquetFile(fh).read(
            columns=["audio", "speaker_id", "id", "text"])
    return (tbl.column("audio").to_pylist(),
            tbl.column("speaker_id").to_pylist(),
            tbl.column("id").to_pylist(),
            tbl.column("text").to_pylist(),
            time.time() - t0)


def process_fetched(fetched, split: str, shard: pathlib.Path,
                    pool: ProcessPoolExecutor) -> dict:
    t0 = time.time()
    audio, talks, segids, texts, dl = fetched
    jobs = list(zip(audio, segids, talks, texts))
    rows = [r for r in pool.map(one_segment, jobs, chunksize=16) if r is not None]
    del audio, jobs, fetched  # release before the next file lands

    df = pd.DataFrame(rows)
    df["split"] = split
    df.to_parquet(shard, index=False)
    n_err = int(df["error"].notna().sum()) if "error" in df else 0
    return {"shard": shard.name, "segments": len(df), "errors": n_err,
            "download_sec": round(dl, 1),
            "extract_sec": round(time.time() - t0, 1)}


def main() -> int:
    from huggingface_hub import HfFileSystem
    OUTDIR.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem(token=get_token())

    jobs = []
    for split in SPLITS:
        base = f"datasets/{DATASET}@{REVISION}/default/{split}"
        for f in sorted(fs.ls(base, detail=True), key=lambda x: x["name"]):
            stem = f"{split}_{pathlib.Path(f['name']).stem}"
            jobs.append((split, f["name"], OUTDIR / f"{stem}.parquet"))
    if LIMIT_FILES:
        jobs = jobs[:LIMIT_FILES]
        print(f"SMOKE TEST: {LIMIT_FILES} file(s) only")

    todo = [j for j in jobs if not j[2].exists()]
    print(f"{len(jobs)} files total, {len(jobs) - len(todo)} already done, "
          f"{len(todo)} to process, {N_PROCS} workers", flush=True)

    # Downloading dominates (measured ~450 s/file vs ~23 s to extract), so files
    # are fetched concurrently and extraction overlaps the next download. The
    # queue is bounded so memory stays near PREFETCH x file size, not the corpus.
    # _progress.json must reflect ALL completed shards, not just this run's,
    # or a resumed run reports 4/107 when 89 are on disk.
    prog_p = OUTDIR / "_progress.json"
    log = []
    if prog_p.exists():
        try:
            log = [r for r in json.loads(prog_p.read_text())
                   if (OUTDIR / r["shard"]).exists()]
        except Exception:
            log = []
    prior = len(log)
    wall0 = time.time()
    with ThreadPoolExecutor(max_workers=PREFETCH) as io_pool, \
            ProcessPoolExecutor(max_workers=N_PROCS) as cpu_pool:
        pending = {io_pool.submit(fetch, fs, p): (s, p, sh)
                   for s, p, sh in todo}
        for i, fut in enumerate(as_completed(pending), 1):
            split, path, shard = pending[fut]
            try:
                info = process_fetched(fut.result(), split, shard, cpu_pool)
            except Exception as exc:  # noqa: BLE001 - keep going, record it
                info = {"shard": shard.name, "segments": 0, "errors": -1,
                        "download_sec": None, "extract_sec": None,
                        "fatal": f"{type(exc).__name__}: {exc}"[:300]}
            log.append(info)
            elapsed = time.time() - wall0
            eta = elapsed / i * (len(todo) - i)
            total_done = prior + i
            print(f"  [{i:>3}/{len(todo)}] ({total_done}/{len(jobs)} total) "
                  f"{info['shard']:<24} "
                  f"segs={info['segments']:>6} err={info['errors']:>3} "
                  f"dl={info['download_sec']}s ext={info['extract_sec']}s "
                  f"elapsed={elapsed / 60:.0f}min eta={eta / 60:.0f}min",
                  flush=True)
            (OUTDIR / "_progress.json").write_text(json.dumps(log, indent=2))

    shards = sorted(OUTDIR.glob("*_[0-9]*.parquet"))
    if not shards:
        raise SystemExit("no shards produced")
    allf = pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True)
    out = OUTDIR / "tedlium_segment_features.parquet"
    allf.to_parquet(out, index=False)

    ok = allf[allf["error"].isna()] if "error" in allf else allf
    summary = {
        "shards": len(shards),
        "segments_total": int(len(allf)),
        "segments_ok": int(len(ok)),
        "segments_failed": int(len(allf) - len(ok)),
        "distinct_talks": int(ok["talk_id"].nunique()),
        "feature_columns": int(len([c for c in ok.columns if c not in META_COLS])),
        "total_audio_hours": round(float(ok["duration_sec"].sum()) / 3600, 2),
        "output_mb": round(out.stat().st_size / 1e6, 1),
    }
    (OUTDIR / "extraction_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n--- extraction summary ---")
    for k, v in summary.items():
        print(f"  {k:<22} {v}")
    print(f"\nwrote {out}")
    print("Download tedlium_segment_features.parquet and "
          "extraction_summary.json; leave the audio behind.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
