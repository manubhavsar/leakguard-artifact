#!/usr/bin/env python3
"""Extract acoustic features from ONE uploaded recording, matching the exact
schema the research pipeline trained on (scripts/phase5_aggregate_acoustic.py).

Why this exists rather than reusing a shortcut: the trained acoustic/fused
models expect 174 specific columns (88 eGeMAPSv02 functionals x {mean, std},
plus 6 derived timing columns, minus 9 columns dropped by the leakage screen
in docs/AUDIT.md). Feeding them anything else produces silently wrong
predictions. So a fresh upload is processed the same way the training corpus
was: segmented, eGeMAPS extracted per segment, aggregated to talk level with
the identical column names in the identical order.

Segmentation uses the ASR's own sentence-level timestamps rather than fixed
windows, because those timestamps are needed anyway for the personalised,
timestamp-linked feedback (app.py). A short upload will have far fewer
segments than the ~113/talk average in training, so the std-across-segments
columns are noisier here -- callers should treat `n_segments` as a reliability
signal, not hide it.

Run standalone for a quick check:  python backend/audio_features.py <file.wav>
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = pathlib.Path(__file__).resolve().parents[1]
REFERENCE_CSV = ROOT / "data" / "processed" / "acoustic_features.csv"

_smile = None


def _get_smile():
    global _smile
    if _smile is None:
        import opensmile
        _smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
    return _smile


def reference_columns() -> list[str]:
    """The exact 174 columns the trained models expect, in order."""
    header = pd.read_csv(REFERENCE_CSV, nrows=0).columns.tolist()
    return [c for c in header if c != "talk_id"]


def extract_segment(signal: np.ndarray, sr: int) -> dict | None:
    dur = len(signal) / sr
    if dur < 0.25:
        return None
    try:
        feats = _get_smile().process_signal(signal, sr)
        return {c: float(v) for c, v in zip(feats.columns, feats.values[0])}
    except Exception:
        return None


def extract_from_segments(wav_path: str | pathlib.Path,
                          segments: list[dict]) -> tuple[dict, dict]:
    """segments: [{"start": float, "end": float, "text": str}, ...] from ASR.

    Returns (features, meta) where features has exactly the 174 reference
    columns (NaN-filled if too few usable segments existed), and meta reports
    how many segments were actually usable, for an honest reliability caveat.
    """
    signal, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)

    rows = []
    for seg in segments:
        s0, s1 = int(seg["start"] * sr), int(seg["end"] * sr)
        chunk = signal[max(0, s0):min(len(signal), s1)]
        if len(chunk) < int(0.25 * sr):
            continue
        f = extract_segment(chunk, sr)
        if f is None:
            continue
        dur = len(chunk) / sr
        n_words = len(str(seg.get("text", "")).split())
        f["_dur"] = dur
        f["_wps"] = n_words / dur if dur > 0 else np.nan
        rows.append(f)

    ref_cols = reference_columns()
    if len(rows) < 2:
        return ({c: np.nan for c in ref_cols},
                {"n_segments_used": len(rows), "reliable": False})

    df = pd.DataFrame(rows)
    param_cols = [c for c in df.columns if not c.startswith("_")]
    agg: dict[str, float] = {}
    for c in param_cols:
        agg[f"{c}_mean"] = float(df[c].mean())
        agg[f"{c}_std"] = float(df[c].std())
    agg["ac_n_segments"] = float(len(df))
    agg["ac_speech_sec"] = float(df["_dur"].sum())
    agg["ac_seg_dur_mean"] = float(df["_dur"].mean())
    agg["ac_seg_dur_sd"] = float(df["_dur"].std())
    agg["ac_wps_mean"] = float(df["_wps"].mean())
    agg["ac_wps_sd"] = float(df["_wps"].std())
    total_words = sum(len(str(s.get("text", "")).split()) for s in segments)
    total_dur = sum(s["end"] - s["start"] for s in segments)
    agg["ac_words_per_sec_overall"] = (total_words / total_dur
                                       if total_dur > 0 else np.nan)

    out = {c: agg.get(c, np.nan) for c in ref_cols}
    meta = {
        "n_segments_used": len(rows),
        "n_segments_total": len(segments),
        "reliable": len(rows) >= 8,  # rough floor; training averaged ~113/talk
    }
    return out, meta


if __name__ == "__main__":
    p = sys.argv[1]
    sig, sr = sf.read(p, dtype="float32", always_2d=False)
    dur = len(sig) / sr
    segs = [{"start": t, "end": min(t + 5, dur), "text": "placeholder"}
            for t in np.arange(0, dur, 5)]
    feats, meta = extract_from_segments(p, segs)
    print(json.dumps(meta, indent=2))
    print(f"{sum(1 for v in feats.values() if v == v)}/{len(feats)} "
          "non-NaN features")
