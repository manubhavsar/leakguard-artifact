#!/usr/bin/env python3
"""Phase 0, step 1: probe every candidate data source for reachability.

This script makes NO assumptions and fabricates NOTHING. It records the literal
HTTP status of each candidate source at run time and writes the result to
outputs/phase0/source_availability.json. Every feasibility claim in the write-up
must be traceable to a row in that file.

Run:  python scripts/phase0_probe_sources.py
"""
from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime, timezone

import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase0"

# (role, name, url, note)
CANDIDATES = [
    # --- Engagement label source (external to model inputs) ---
    (
        "label",
        "ROC-HCI tedanalytics index.csv",
        "https://raw.githubusercontent.com/ROC-HCI/tedanalytics/master/index.csv",
        "Per-talk counts for 14 TED viewer rating categories + total views. "
        "Labels come from ted.com viewers, not from our features.",
    ),
    (
        "label_meta",
        "ROC-HCI tedanalytics talk metadata CSV",
        "https://raw.githubusercontent.com/ROC-HCI/tedanalytics/master/"
        "TED%20Talks%20as%20of%2010.18.2017.csv",
        "speaker_name / headline / event / published date. Needed to map talk "
        "titles to speaker+year so audio can be joined.",
    ),
    (
        "label_alt",
        "Kaggle rounakbanik/ted-talks",
        "https://www.kaggle.com/datasets/rounakbanik/ted-talks",
        "Same ratings JSON; requires Kaggle account + API token.",
    ),
    # --- Matched audio source ---
    (
        "audio",
        "HuggingFace LIUM/tedlium (release3)",
        "https://huggingface.co/api/datasets/LIUM/tedlium",
        "2351 TED talks, 452h, 16kHz, aligned transcripts. Gated: needs HF "
        "account, licence acceptance and a read token.",
    ),
    (
        "audio",
        "OpenSLR SLR51 (TED-LIUM 3)",
        "https://www.openslr.org/resources/51/TEDLIUM_release-3.tgz",
        "Historic canonical mirror.",
    ),
    (
        "audio",
        "OpenSLR SLR19 (TED-LIUM 2)",
        "https://www.openslr.org/19/",
        "1495 talks, 207h.",
    ),
    (
        "audio",
        "OpenSLR SLR7 (TED-LIUM 1)",
        "https://www.openslr.org/7/",
        "774 talks, 118h.",
    ),
    (
        "audio",
        "openslr.trmal.net mirror SLR51",
        "https://openslr.trmal.net/51/",
        "Community mirror of OpenSLR.",
    ),
    # --- Control: proves the probe can distinguish reachable from gated ---
    (
        "control",
        "HuggingFace openslr/librispeech_asr (ungated control)",
        "https://huggingface.co/api/datasets/openslr/librispeech_asr",
        "Control: an ungated HF dataset. If this is 200 while LIUM/tedlium is "
        "401, the 401 is gating, not a network problem.",
    ),
]

# OpenSLR serves its 'Resource not found' page with HTTP 200, so status alone
# is not enough; we look at the body too.
SOFT_404_MARKERS = ("resource not found", "404 not found")


def probe(url: str) -> dict:
    try:
        r = requests.get(url, timeout=40, stream=True, allow_redirects=True,
                         headers={"User-Agent": "phase0-probe/1.0"})
        body = r.raw.read(4096, decode_content=True) or b""
        text = body.decode("utf-8", "replace").lower()
        soft404 = any(m in text for m in SOFT_404_MARKERS)
        return {
            "http_status": r.status_code,
            "final_url": r.url,
            "content_type": r.headers.get("Content-Type"),
            "content_length": r.headers.get("Content-Length"),
            "soft_404": soft404,
            "usable": bool(r.status_code == 200 and not soft404),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 - we want the literal failure text
        return {
            "http_status": None, "final_url": None, "content_type": None,
            "content_length": None, "soft_404": None, "usable": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for role, name, url, note in CANDIDATES:
        res = probe(url)
        results.append({"role": role, "name": name, "url": url, "note": note, **res})
        flag = "OK  " if res["usable"] else "FAIL"
        detail = res["error"] or f"HTTP {res['http_status']}" + (
            " (soft-404 page)" if res["soft_404"] else "")
        print(f"[{flag}] {role:<10} {name:<48} {detail}")

    payload = {
        "probed_at_utc": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    path = OUT / "source_availability.json"
    path.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {path.relative_to(ROOT)}")

    usable_audio = [r for r in results if r["role"] == "audio" and r["usable"]]
    if not usable_audio:
        print("\nNOTE: no ungated audio source reachable. Matched TED audio "
              "requires an authenticated HuggingFace token (see docs/DATA.md). "
              "Do not substitute any other corpus or synthetic audio.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
