#!/usr/bin/env python3
"""FastAPI service: upload a presentation, get an engagement prediction and
grounded coaching -- text-only from a transcript, or text+audio (the fused
model) from an uploaded recording with real acoustic features extracted.

Written from scratch rather than carried over. Things the previous version of
this project got wrong are fixed by construction here:

  * Audio and text are INDEPENDENT stages. The old version gated acoustic
    inference on transcript success, so an ASR failure silently discarded
    audio features that were perfectly computable. Here each stage records
    its own status and the response says which ones ran.
  * Nothing is fabricated on failure. If ASR is unavailable the response says
    so and returns no prediction, rather than substituting placeholder text.
  * The fused model is used when audio is genuinely usable (>=8 reliable
    segments; see backend/audio_features.py), not asserted regardless.
    Uploads that fail that bar fall back to the text-only model and say so.

Every coaching claim is rule-derived from feature percentiles (see
coaching.py); the LLM only phrases them, and the response carries the
verification result so a caller can see whether the narrative stayed inside
its evidence. Timestamped "moments" reference actual spoken sentences from
the upload, not invented examples, and the original media is kept so the
frontend can play back and seek to each one.

Run:  uvicorn backend.app:app --reload
"""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import uuid
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from joblib import load
import pandas as pd
import soundfile as sf

import db

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
STATIC = pathlib.Path(__file__).resolve().parent / "static"
UPLOADS = STATIC / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Presentation Engagement Analyzer",
              description="Speech and linguistic analysis of presentations",
              version="1.1")
app.mount("/assets", StaticFiles(directory=STATIC), name="assets")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


_state: dict[str, Any] = {}


def _load():
    if "text_model" not in _state:
        p = MODELS / "engagement_text.joblib"
        if not p.exists():
            raise HTTPException(503, "text model artifact missing; run "
                                     "python backend/train_artifact.py")
        _state["text_model"] = load(p)
        _state["text_meta"] = json.loads((MODELS / "engagement_text.json").read_text())
        fp = MODELS / "engagement_fused.joblib"
        if fp.exists():
            _state["fused_model"] = load(fp)
            _state["fused_meta"] = json.loads((MODELS / "engagement_fused.json").read_text())
        from coaching import Coach
        _state["coach"] = Coach()
    return _state


def extract_audio(src: pathlib.Path) -> pathlib.Path | None:
    """Video/audio -> 16 kHz mono wav. Returns None if ffmpeg is unavailable."""
    if shutil.which("ffmpeg") is None:
        return None
    out = src.with_suffix(".16k.wav")
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", "16000",
         "-vn", str(out)], capture_output=True)
    return out if r.returncode == 0 and out.exists() else None


def transcribe(wav: pathlib.Path) -> tuple[str | None, list[dict], str]:
    """ASR with sentence-level timestamps. Returns (text, segments, status)."""
    try:
        from faster_whisper import WhisperModel
        model = _state.setdefault("asr", WhisperModel("base", device="cpu",
                                                      compute_type="int8"))
        segs, _ = model.transcribe(str(wav))
        segments = [{"start": float(s.start), "end": float(s.end),
                    "text": s.text.strip()} for s in segs]
        text = " ".join(s["text"] for s in segments).strip()
        return text, segments, "ok"
    except ImportError:
        return None, [], "faster-whisper not installed"
    except Exception as exc:  # noqa: BLE001
        return None, [], f"{type(exc).__name__}: {exc}"


def find_moments(segments: list[dict], max_n: int = 4) -> list[dict]:
    """Timestamped, quoted instances from the ACTUAL transcript -- never
    invented. Simple, defensible heuristics only; each moment states why it
    was picked so a viewer can judge for themselves rather than take our
    word for it."""
    if len(segments) < 3:
        return []
    moments = []

    # longest pause between consecutive segments
    gaps = [(segments[i + 1]["start"] - segments[i]["end"], i)
            for i in range(len(segments) - 1)]
    if gaps:
        gap, i = max(gaps)
        if gap > 1.0:
            moments.append({
                "start": segments[i]["end"], "end": segments[i + 1]["start"],
                "quote": segments[i]["text"][-80:],
                "reason": f"Longest pause in the talk ({gap:.1f}s) after this line",
            })

    # a rhetorical/direct question
    for s in segments:
        if "?" in s["text"]:
            moments.append({"start": s["start"], "end": s["end"],
                            "quote": s["text"],
                            "reason": "A question posed directly to the audience"})
            break

    # fastest-paced segment (words/sec), minimum length to avoid noise
    paced = [(len(s["text"].split()) / max(s["end"] - s["start"], 0.5), i)
             for i, s in enumerate(segments) if s["end"] - s["start"] >= 1.5]
    if paced:
        rate, i = max(paced)
        moments.append({"start": segments[i]["start"], "end": segments[i]["end"],
                        "quote": segments[i]["text"],
                        "reason": f"Fastest-paced moment (~{rate:.1f} words/sec)"})

    # most deliberate (slowest) segment
    if paced:
        rate, i = min(paced)
        moments.append({"start": segments[i]["start"], "end": segments[i]["end"],
                        "quote": segments[i]["text"],
                        "reason": f"Most deliberate moment (~{rate:.1f} words/sec)"})

    seen_starts = set()
    unique = []
    for m in moments:
        if m["start"] not in seen_starts:
            seen_starts.add(m["start"])
            unique.append(m)
    return sorted(unique, key=lambda m: m["start"])[:max_n]


def predict(st: dict, feats: dict, audio_feats: dict | None, audio_reliable: bool):
    """Fused model when audio is genuinely usable, text-only otherwise.
    Returns (level, perf, model_name) -- never guesses which model ran."""
    if audio_feats and audio_reliable and "fused_model" in st:
        fm = st["fused_model"]
        row = {c: feats.get(c) for c in fm["text_features"]}
        row.update({c: audio_feats.get(c) for c in fm["audio_features"]})
        X = pd.DataFrame([row])
        level = str(fm["pipeline"].predict(X)[0])
        return level, st["fused_meta"]["performance"], "fused (text + audio)"
    tm = st["text_model"]
    X = pd.DataFrame([{c: feats.get(c) for c in tm["features"]}])
    level = str(tm["pipeline"].predict(X)[0])
    return level, st["text_meta"]["performance"], "text-only"


@app.get("/health")
def health():
    p = MODELS / "engagement_text.joblib"
    fp = MODELS / "engagement_fused.joblib"
    return {"status": "ok", "text_model_present": p.exists(),
            "fused_model_present": fp.exists(),
            "ffmpeg": shutil.which("ffmpeg") is not None}


@app.post("/analyze/text")
def analyze_text(payload: dict):
    """Analyse a transcript directly -- no audio, no ASR, text-only model."""
    text = (payload or {}).get("transcript", "")
    if len(text.split()) < 50:
        raise HTTPException(400, "transcript too short (need >= 50 words)")
    st = _load()
    from phase3_extract_text_features import features, strip_markers
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    dur = float((payload or {}).get("duration_sec") or
                max(1.0, len(text.split()) / 2.4))
    feats = features(strip_markers(text), dur, SentimentIntensityAnalyzer())
    if not feats:
        raise HTTPException(400, "transcript too short to featurise")
    level, perf, model_used = predict(st, feats, None, False)
    report = st["coach"].report(feats, level)
    payload = {
        "engagement_level": level,
        "model_used": model_used,
        "stages": {"audio": "not supplied", "asr": "not needed",
                   "text_features": "ok", "prediction": "ok"},
        "model_performance": perf,
        "caveat": st["text_meta"]["caveat"],
        "moments": [],
        "media_url": None,
        **{k: v for k, v in report.items() if k != "engagement_level"},
    }
    aid = db.save_analysis(source_type="text", filename=None,
                           duration_sec=dur, transcript_words=len(text.split()),
                           report=payload)
    payload["analysis_id"] = aid
    return JSONResponse(payload)


@app.post("/analyze/upload")
async def analyze_upload(file: UploadFile = File(...)):
    """Upload audio or video. Audio and text stages are independent; the fused
    model runs when real acoustic features clear a reliability floor."""
    st = _load()
    stages = {"audio": "pending", "asr": "pending", "acoustic_features": "pending",
              "text_features": "pending", "prediction": "pending"}
    raw = await file.read()
    ext = pathlib.Path(file.filename or "upload.bin").suffix or ".bin"
    media_id = str(uuid.uuid4())
    media_path = UPLOADS / f"{media_id}{ext}"
    media_path.write_bytes(raw)

    with tempfile.TemporaryDirectory() as td:
        src = pathlib.Path(td) / (file.filename or "upload.bin")
        src.write_bytes(raw)

        wav = extract_audio(src)
        stages["audio"] = "ok" if wav else "ffmpeg unavailable or decode failed"
        text, segments, asr_status = (transcribe(wav) if wav else (None, [], "no audio"))
        stages["asr"] = asr_status

        if not text:
            media_path.unlink(missing_ok=True)
            return JSONResponse(status_code=503, content={
                "error": "no transcript could be produced",
                "stages": stages,
                "hint": ("install ffmpeg and faster-whisper, or POST the "
                         "transcript directly to /analyze/text"),
                "note": "no prediction is returned rather than a fabricated one",
            })

        from phase3_extract_text_features import features, strip_markers
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        dur = float(len(sf.read(str(wav))[0]) / 16000) if wav else 0.0
        feats = features(strip_markers(text), dur or 1.0,
                         SentimentIntensityAnalyzer())
        if not feats:
            media_path.unlink(missing_ok=True)
            stages["text_features"] = "transcript too short"
            return JSONResponse(status_code=422,
                                content={"error": "transcript too short",
                                         "stages": stages})
        stages["text_features"] = "ok"

        audio_feats, audio_reliable = None, False
        if wav and segments:
            try:
                from audio_features import extract_from_segments
                audio_feats, ameta = extract_from_segments(wav, segments)
                audio_reliable = ameta.get("reliable", False)
                stages["acoustic_features"] = (
                    f"ok ({ameta['n_segments_used']} segments)" if audio_reliable
                    else f"too few usable segments ({ameta['n_segments_used']}) "
                         "for reliable acoustic features -- using text-only model")
            except Exception as exc:  # noqa: BLE001
                stages["acoustic_features"] = f"failed: {type(exc).__name__}: {exc}"
        else:
            stages["acoustic_features"] = "no audio"

        level, perf, model_used = predict(st, feats, audio_feats, audio_reliable)
        stages["prediction"] = f"ok ({model_used})"
        moments = find_moments(segments)
        report = st["coach"].report(feats, level,
                                    audio_feats if audio_reliable else None,
                                    moments=moments)

        payload = {
            "engagement_level": level,
            "model_used": model_used,
            "duration_sec": round(dur, 1),
            "transcript_words": len(text.split()),
            "stages": stages,
            "model_performance": perf,
            "caveat": (st["fused_meta"]["caveat"] if model_used.startswith("fused")
                      else st["text_meta"]["caveat"]),
            "moments": moments,
            "media_url": f"/assets/uploads/{media_path.name}",
            **{k: v for k, v in report.items() if k != "engagement_level"},
        }
        aid = db.save_analysis(source_type="upload", filename=file.filename,
                               duration_sec=dur, transcript_words=len(text.split()),
                               report=payload)
        payload["analysis_id"] = aid
        return JSONResponse(payload)


@app.get("/api/history")
def history(limit: int = 50):
    return {"analyses": db.list_analyses(limit=limit), "stats": db.stats()}


@app.get("/api/history/{analysis_id}")
def history_item(analysis_id: str):
    rec = db.get_analysis(analysis_id)
    if not rec:
        raise HTTPException(404, "not found")
    return rec


@app.delete("/api/history/{analysis_id}")
def history_delete(analysis_id: str):
    if not db.delete_analysis(analysis_id):
        raise HTTPException(404, "not found")
    return {"deleted": analysis_id}
