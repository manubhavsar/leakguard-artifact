#!/usr/bin/env python3
"""Phase 1, step 1: measure the real overlap between labelled talks and TED-LIUM audio.

Parquet is columnar, so the talk-id column of a 52 GB corpus can be read over
HTTP range requests without transferring any audio. This establishes the exact
joinable sample size BEFORE committing to a multi-hour download.

Writes outputs/phase1/audio_coverage.json and data/interim/tedlium_talk_ids.csv.

Requires HF_TOKEN in the environment (never hard-code it, never commit it).

Run:  HF_TOKEN=... python scripts/phase1_probe_audio_coverage.py
"""
from __future__ import annotations

import csv
import json
import os
import pathlib
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase1"
INTERIM = ROOT / "data" / "interim"

# TED-LIUM release 3 mirror. The canonical LIUM/tedlium repo was removed from
# the Hub (404); this mirror carries the same release-3 audio and segmentation.
DATASET = "sanchit-gandhi/tedlium-data"
REVISION = "refs%2Fconvert%2Fparquet"
SPLITS = ["train", "validation", "test"]
N_WORKERS = 8


def scan(fs: HfFileSystem, path: str) -> list[str]:
    """Return the speaker_id (talk id) of every segment in one parquet file."""
    with fs.open(path, "rb") as fh:
        tbl = pq.ParquetFile(fh).read(columns=["speaker_id"])
    return tbl.column("speaker_id").to_pylist()


def main() -> int:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN not set. Export it; do not write it to a file.")

    OUT.mkdir(parents=True, exist_ok=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem(token=token)

    jobs: list[tuple[str, str]] = []
    total_bytes = 0
    for split in SPLITS:
        base = f"datasets/{DATASET}@{REVISION}/default/{split}"
        for f in fs.ls(base, detail=True):
            jobs.append((split, f["name"]))
            total_bytes += f["size"]
    print(f"{len(jobs)} parquet files, {total_bytes / 1e9:.2f} GB on disk "
          f"(only the talk-id column is transferred)", flush=True)

    seg_per_talk: Counter[str] = Counter()
    split_of: dict[str, str] = {}
    done = 0

    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(scan, fs, path): split for split, path in jobs}
        for fut in as_completed(futs):
            split = futs[fut]
            for sid in fut.result():
                seg_per_talk[sid] += 1
                split_of.setdefault(sid, split)
            done += 1
            print(f"  [{done:>3}/{len(jobs)}] talks so far: "
                  f"{len(seg_per_talk):>5}", flush=True)

    total_segments = sum(seg_per_talk.values())
    by_split = Counter(split_of.values())
    print(f"\nsegments: {total_segments:,}   distinct talks: {len(seg_per_talk):,}")
    for sp, n in sorted(by_split.items()):
        print(f"  {sp:<12} {n:>5} talks")

    rows = [{"talk_id": t, "n_segments": n, "split": split_of[t]}
            for t, n in sorted(seg_per_talk.items())]
    with open(INTERIM / "tedlium_talk_ids.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["talk_id", "n_segments", "split"])
        w.writeheader()
        w.writerows(rows)

    payload = {
        "probed_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": DATASET,
        "revision": "refs/convert/parquet",
        "n_parquet_files": len(jobs),
        "total_parquet_bytes": total_bytes,
        "total_segments": total_segments,
        "distinct_talks": len(seg_per_talk),
        "talks_by_split": dict(by_split),
        "example_talk_ids": [r["talk_id"] for r in rows[:10]],
    }
    (OUT / "audio_coverage.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {(OUT / 'audio_coverage.json').relative_to(ROOT)}")
    print(f"wrote {(INTERIM / 'tedlium_talk_ids.csv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
