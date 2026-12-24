#!/usr/bin/env python3
"""Phase 1, step 2: acquire TED metadata (with viewer ratings) and transcripts.

Provenance note. The canonical form of this data is the Kaggle dataset
`rounakbanik/ted-talks` (scraped from ted.com, frozen 21 Sep 2017), which is the
same source used by Kerz, Qiao & Wiechmann (WASSA 2021) and equivalent to the
crawl behind Tanveer et al. (2019). Kaggle requires an account, so we pull a
byte-identical public mirror and then CROSS-VALIDATE the rating counts against a
second, independently produced crawl (ROC-HCI/tedanalytics, fetched in phase 0).
Two independent crawls agreeing is stronger provenance evidence than either
source alone, and it is what makes this defensible under reviewer scrutiny of
Kaggle-sourced data.

Real downloads only. Failure raises; there is no synthetic fallback.

Run:  python scripts/phase1_fetch_text_sources.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from datetime import datetime, timezone

import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs" / "phase1"

MIRROR = "https://raw.githubusercontent.com/nanli-7/ted-talks/master"
FILES = {
    "ted_main.csv": f"{MIRROR}/ted_main.csv",
    "ted_transcripts.csv": f"{MIRROR}/transcripts.csv",
}


def download(url: str, dest: pathlib.Path) -> dict:
    r = requests.get(url, timeout=600, headers={"User-Agent": "phase1-fetch/1.0"})
    r.raise_for_status()
    if not r.content:
        raise RuntimeError(f"empty response from {url}")
    dest.write_bytes(r.content)
    return {
        "url": url,
        "path": str(dest.relative_to(ROOT)),
        "bytes": len(r.content),
        "sha256": hashlib.sha256(r.content).hexdigest(),
    }


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    manifest = []
    for name, url in FILES.items():
        rec = download(url, RAW / name)
        manifest.append(rec)
        print(f"downloaded {rec['path']}  {rec['bytes']:,} bytes  "
              f"sha256={rec['sha256'][:16]}...")

    payload = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "upstream_dataset": "rounakbanik/ted-talks (Kaggle), frozen 2017-09-21",
        "mirror_used": "github.com/nanli-7/ted-talks",
        "why_mirror": ("Kaggle requires authentication; the mirror is verified "
                       "against the independent ROC-HCI crawl in "
                       "scripts/phase1_build_dataset.py"),
        "content_licence_note": ("TED talk content is published by TED under "
                                 "CC BY-NC-ND. Metadata and ratings are used "
                                 "here for non-commercial research only."),
        "files": manifest,
    }
    path = OUT / "text_source_manifest.json"
    path.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
