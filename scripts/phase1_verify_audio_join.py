#!/usr/bin/env python3
"""Phase 1, step 4: verify the talk<->audio join against TED-LIUM's own text.

Matching a talk to its audio on speaker name + year alone is not safe: a speaker
who gave two talks in the same year produces two labelled talks claiming one
audio recording, and only one of them is right. Pairing a transcript with the
wrong audio would silently corrupt every multimodal result downstream.

So we verify. TED-LIUM ships its own transcript for each recording. We read that
text column (columnar parquet, no audio transferred), and score every candidate
pairing by word overlap against the official TED transcript. A pairing is
accepted only if it is both the best candidate and clears a similarity floor.

Writes outputs/phase1/audio_join_verification.json and
data/interim/tedlium_talk_text.csv.

Run:  HF_TOKEN=... python scripts/phase1_verify_audio_join.py
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase1"
INTERIM = ROOT / "data" / "interim"
PROC = ROOT / "data" / "processed"

DATASET = "sanchit-gandhi/tedlium-data"
REVISION = "refs%2Fconvert%2Fparquet"
SPLITS = ["train", "validation", "test"]
N_WORKERS = 8
SIM_FLOOR = 0.30   # Jaccard over content-word sets; see calibration in report

STOP = set("""a an the and or but if then than that this these those of in on at to
for with from by as is are was were be been being it its it's he she they them his
her their we you i my our your not no so such very can will just what which who whom
whose how when where why all any some most more much many two one do does did done
about into over under again further once here there both each few other own same too
s t don now""".split())


def scan(fs: HfFileSystem, path: str) -> list[tuple[str, str]]:
    with fs.open(path, "rb") as fh:
        tbl = pq.ParquetFile(fh).read(columns=["speaker_id", "text"])
    return list(zip(tbl.column("speaker_id").to_pylist(),
                    tbl.column("text").to_pylist()))


def content_words(text: str) -> set[str]:
    toks = re.findall(r"[a-z']+", str(text).lower())
    return {t for t in toks if t not in STOP and len(t) > 2}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def main() -> int:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN not set. Export it; do not write it to a file.")
    OUT.mkdir(parents=True, exist_ok=True)

    ds_p = PROC / "ted_engagement_dataset.csv"
    ids_p = INTERIM / "tedlium_talk_ids.csv"
    for p in (ds_p, ids_p):
        if not p.exists():
            raise SystemExit(f"missing {p}; run the earlier phase 1 scripts first")

    # ---- gather TED-LIUM text per talk (cached) ----
    txt_p = INTERIM / "tedlium_talk_text.csv"
    if txt_p.exists():
        print(f"reusing cached {txt_p.relative_to(ROOT)}")
        tl_text = pd.read_csv(txt_p).set_index("talk_id")["text"].to_dict()
    else:
        fs = HfFileSystem(token=token)
        jobs = []
        for split in SPLITS:
            base = f"datasets/{DATASET}@{REVISION}/default/{split}"
            jobs += [f["name"] for f in fs.ls(base, detail=True)]
        print(f"reading text column from {len(jobs)} parquet files "
              f"(no audio transferred)", flush=True)
        acc: dict[str, list[str]] = defaultdict(list)
        done = 0
        with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            futs = [ex.submit(scan, fs, p) for p in jobs]
            for fut in as_completed(futs):
                for sid, text in fut.result():
                    acc[sid].append(text)
                done += 1
                print(f"  [{done:>3}/{len(jobs)}] talks: {len(acc):>5}", flush=True)
        tl_text = {k: " ".join(v) for k, v in acc.items()}
        pd.DataFrame({"talk_id": list(tl_text), "text": list(tl_text.values())}) \
          .to_csv(txt_p, index=False)
        print(f"wrote {txt_p.relative_to(ROOT)}")

    tl_words = {k: content_words(v) for k, v in tl_text.items()}

    # ---- build candidate pairings by speaker+year, then verify by text ----
    df = pd.read_csv(ds_p)
    tl = pd.read_csv(ids_p)
    parsed = tl["talk_id"].str.extract(r"^(?P<spk>[A-Za-z\-']+)_(?P<yr>\d{4})")
    tl["spk_key"] = parsed["spk"].str.lower().str.replace(r"[^a-z]", "",
                                                          regex=True)
    tl["yr"] = pd.to_numeric(parsed["yr"], errors="coerce")

    by_spk: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for _, r in tl.dropna(subset=["yr"]).iterrows():
        by_spk[r["spk_key"]].append((int(r["yr"]), r["talk_id"]))

    df["speaker_key"] = df["speaker"].str.lower().str.replace(r"[^a-z]", "",
                                                              regex=True)
    df["transcript_words"] = df["transcript"].map(content_words)

    rows = []
    for _, r in df.iterrows():
        cands = by_spk.get(r["speaker_key"], [])
        # allow +/-1 year slack, then let text decide
        cands = [tid for yr, tid in cands
                 if abs(yr - int(r["film_year"])) <= 1
                 or abs(yr - int(str(r["publish_date"])[:4])) <= 1]
        scored = sorted(((jaccard(r["transcript_words"], tl_words.get(t, set())), t)
                         for t in cands), reverse=True)
        best_sim, best = (scored[0] if scored else (0.0, None))
        runner = scored[1][0] if len(scored) > 1 else 0.0
        rows.append({"talk_id": r["talk_id"], "n_candidates": len(cands),
                     "best_tedlium_id": best, "best_sim": round(best_sim, 4),
                     "runner_up_sim": round(runner, 4)})
    ver = pd.DataFrame(rows)

    # A pairing is accepted only if it clears the similarity floor. Because the
    # floor is applied per talk, two talks can no longer silently share audio:
    # the wrong one scores far lower and is rejected.
    ver["accepted"] = (ver["best_sim"] >= SIM_FLOOR) & ver["best_tedlium_id"].notna()

    # Enforce one-to-one: if two accepted talks still claim the same recording,
    # keep the better-scoring one and reject the other.
    ver = ver.sort_values("best_sim", ascending=False)
    seen: set[str] = set()
    keep = []
    for _, r in ver.iterrows():
        if r["accepted"] and r["best_tedlium_id"] not in seen:
            seen.add(r["best_tedlium_id"])
            keep.append(True)
        else:
            keep.append(False)
    ver["accepted"] = keep
    ver = ver.sort_values("talk_id")

    n_cand = int((ver["n_candidates"] > 0).sum())
    n_acc = int(ver["accepted"].sum())
    acc = ver[ver["accepted"]]
    rej = ver[(~ver["accepted"]) & (ver["n_candidates"] > 0)]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "similarity": "Jaccard over content-word sets (stopwords removed)",
        "similarity_floor": SIM_FLOOR,
        "labelled_talks": int(len(df)),
        "with_speaker_year_candidate": n_cand,
        "accepted_after_text_verification": n_acc,
        "rejected": int(len(rej)),
        "one_to_one_enforced": True,
        "accepted_sim_mean": round(float(acc["best_sim"].mean()), 4),
        "accepted_sim_min": round(float(acc["best_sim"].min()), 4),
        "accepted_sim_p05": round(float(acc["best_sim"].quantile(0.05)), 4),
        "rejected_sim_mean": round(float(rej["best_sim"].mean()), 4) if len(rej) else None,
        "margin_over_runner_up_mean": round(
            float((acc["best_sim"] - acc["runner_up_sim"]).mean()), 4),
    }
    ver.to_csv(OUT / "audio_join_verification.csv", index=False)
    (OUT / "audio_join_verification.json").write_text(json.dumps(report, indent=2))

    print("\n--- audio join verification ---")
    print(f"  labelled talks                       : {len(df)}")
    print(f"  had a speaker+year candidate         : {n_cand}")
    print(f"  ACCEPTED after text verification     : {n_acc}")
    print(f"  rejected (wrong or unverifiable)     : {len(rej)}")
    print(f"  accepted similarity  mean {report['accepted_sim_mean']:.3f}  "
          f"min {report['accepted_sim_min']:.3f}  "
          f"p05 {report['accepted_sim_p05']:.3f}")
    if len(rej):
        print(f"  rejected similarity  mean {report['rejected_sim_mean']:.3f}")
    print(f"  mean margin over runner-up           : "
          f"{report['margin_over_runner_up_mean']:.3f}")
    print(f"\nwrote {(OUT / 'audio_join_verification.csv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
