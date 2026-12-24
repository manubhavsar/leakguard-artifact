#!/usr/bin/env python3
"""Phase 0, step 2: download the external engagement-label source.

The label source is per-talk counts of TED viewer rating categories, collected
from ted.com visitors. These are audience annotations recorded independently of
anything this project computes, so they satisfy the "label must be external to
model inputs" constraint.

This script downloads real files only. If a download fails it raises. There is
no synthetic fallback and there must never be one.

Run:  python scripts/phase0_fetch_label_source.py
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
OUT = ROOT / "outputs" / "phase0"

FILES = {
    "ted_ratings_index.csv": (
        "https://raw.githubusercontent.com/ROC-HCI/tedanalytics/master/index.csv"
    ),
    "ted_talk_metadata.csv": (
        "https://raw.githubusercontent.com/ROC-HCI/tedanalytics/master/"
        "TED%20Talks%20as%20of%2010.18.2017.csv"
    ),
}


def download(url: str, dest: pathlib.Path) -> dict:
    r = requests.get(url, timeout=120, headers={"User-Agent": "phase0-fetch/1.0"})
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
        "provenance": (
            "ROC-HCI/tedanalytics (University of Rochester). Rating counts were "
            "crawled from ted.com by the dataset authors and used in Tanveer et "
            "al., 'Predicting TED Talk Ratings from Language and Prosody' "
            "(arXiv:1906.03940) and 'A Causality-Guided Prediction of the TED "
            "Talk Ratings...' (arXiv:1905.08392)."
        ),
        "files": manifest,
    }
    path = OUT / "label_source_manifest.json"
    path.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
