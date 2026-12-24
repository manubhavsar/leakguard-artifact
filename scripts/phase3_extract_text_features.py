#!/usr/bin/env python3
"""Phase 3: linguistic feature extraction from TED transcripts.

CRITICAL: TED transcripts embed audience reactions as parenthetical markers --
"(Laughter)", "(Applause)". Those are the outcome written into the input. In this
dataset (Applause) counts correlate +0.34 with the engagement label and appear in
1,949 of 2,047 talks. Any model fed raw TED transcript text is partly reading the
audience's response rather than the speaker's language.

So this script strips every parenthetical marker before computing linguistic
features, and extracts the reaction markers SEPARATELY into their own columns.
The separation is the point: phase 3 experiments can then measure exactly how
much those markers inflate performance, instead of silently benefiting from them.

Feature families (all from open tools -- LIWC is proprietary and deliberately
avoided so the pipeline stays reproducible):
  1. readability        -- Flesch, Flesch-Kincaid, Gunning Fog, SMOG, ARI
  2. lexical richness   -- TTR, Guiraud root TTR, hapax ratio, word length
  3. syntactic proxies  -- sentence length mean/sd, clause and conjunction density
  4. discourse markers  -- pronoun person, hedges, boosters, negation, cognition
  5. sentiment dynamics -- VADER per sentence: mean, sd, range, swings, trajectory
  6. delivery rhetoric  -- question and exclamation density, repetition, pacing

Run:  python scripts/phase3_extract_text_features.py
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import textstat
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase3"

PAREN = re.compile(r"\(([^)]{0,40})\)")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
WORD = re.compile(r"[A-Za-z']+")

# Audience-reaction markers: the outcome leaking into the input.
REACTION = {"laughter": r"\(Laughter[^)]*\)", "applause": r"\(Applause[^)]*\)",
            "cheers": r"\(Cheer[^)]*\)", "laughs": r"\(Laughs[^)]*\)"}

# Open, documented word lists standing in for LIWC categories.
LEX = {
    "pron_first_sg": "i me my mine myself",
    "pron_first_pl": "we us our ours ourselves",
    "pron_second": "you your yours yourself yourselves",
    "pron_third": "he him his she her hers they them their theirs",
    "hedge": ("maybe perhaps possibly probably might may could seems appears "
              "suggest suggests roughly somewhat fairly rather arguably likely "
              "presumably apparently sort kind guess suppose"),
    "booster": ("very really extremely absolutely completely totally clearly "
                "obviously definitely certainly indeed always never huge "
                "enormous massive incredibly remarkably profoundly"),
    "negation": "no not never none nobody nothing neither nor cannot without",
    "cognition": ("think know believe understand realize consider reason "
                  "because therefore thus hence why how question answer "
                  "problem solution idea"),
    "causal": "because therefore thus hence consequently since so reason cause",
    "social": ("people person human community society together family friend "
               "everyone someone anybody children women men"),
    "temporal": ("now then today yesterday tomorrow year years time when while "
                 "before after during future past"),
    "numeric": ("percent million billion thousand hundred number data statistic "
                "statistics average"),
    "subordinator": ("although though whereas while because since unless until "
                     "whenever wherever if whether that which who whom whose"),
}
LEX = {k: set(v.split()) for k, v in LEX.items()}

CONTOUR_N = 20  # resampled sentiment trajectory length (Tanveer et al. idea)


def strip_markers(text: str) -> str:
    """Remove every parenthetical annotation, reaction markers included."""
    return " ".join(PAREN.sub(" ", str(text)).split())


def safe(fn, *a, default=np.nan):
    try:
        v = fn(*a)
        return float(v) if v is not None and np.isfinite(float(v)) else default
    except Exception:
        return default


def features(clean: str, duration_sec: float, vader) -> dict:
    words = [w.lower() for w in WORD.findall(clean)]
    n_w = len(words)
    sents = [s for s in SENT_SPLIT.split(clean) if s.strip()]
    n_s = len(sents)
    f: dict[str, float] = {}

    if n_w < 50 or n_s < 3:
        return f  # caller drops these

    # 1. readability
    f["read_flesch_ease"] = safe(textstat.flesch_reading_ease, clean)
    f["read_flesch_kincaid"] = safe(textstat.flesch_kincaid_grade, clean)
    f["read_gunning_fog"] = safe(textstat.gunning_fog, clean)
    f["read_smog"] = safe(textstat.smog_index, clean)
    f["read_ari"] = safe(textstat.automated_readability_index, clean)
    f["read_pct_difficult_words"] = safe(
        lambda t: textstat.difficult_words(t) / max(n_w, 1), clean)

    # 2. lexical richness
    types = set(words)
    counts = pd.Series(words).value_counts()
    f["lex_ttr"] = len(types) / n_w
    f["lex_root_ttr"] = len(types) / np.sqrt(n_w)          # Guiraud
    f["lex_hapax_ratio"] = float((counts == 1).sum()) / len(types)
    f["lex_mean_word_len"] = float(np.mean([len(w) for w in words]))
    f["lex_sd_word_len"] = float(np.std([len(w) for w in words]))
    f["lex_long_word_ratio"] = float(np.mean([len(w) >= 7 for w in words]))
    f["lex_top10_coverage"] = float(counts.head(10).sum()) / n_w

    # 3. syntactic proxies
    slen = [len(WORD.findall(s)) for s in sents]
    f["syn_sent_len_mean"] = float(np.mean(slen))
    f["syn_sent_len_sd"] = float(np.std(slen))
    f["syn_sent_len_max"] = float(np.max(slen))
    f["syn_comma_per_sent"] = clean.count(",") / n_s
    f["syn_short_sent_ratio"] = float(np.mean([s <= 5 for s in slen]))
    f["syn_long_sent_ratio"] = float(np.mean([s >= 25 for s in slen]))

    # 4. discourse markers, as rate per 1000 words
    for name, vocab in LEX.items():
        f[f"disc_{name}_per1k"] = 1000.0 * sum(w in vocab for w in words) / n_w

    # 5. sentiment dynamics
    comps = np.array([vader.polarity_scores(s)["compound"] for s in sents])
    f["sent_mean"] = float(comps.mean())
    f["sent_sd"] = float(comps.std())
    f["sent_range"] = float(comps.max() - comps.min())
    f["sent_pos_ratio"] = float((comps > 0.05).mean())
    f["sent_neg_ratio"] = float((comps < -0.05).mean())
    f["sent_neutral_ratio"] = float((np.abs(comps) <= 0.05).mean())
    # "swings": mean absolute change between consecutive sentences
    d = np.diff(comps)
    f["sent_swing_mean_abs"] = float(np.mean(np.abs(d))) if len(d) else 0.0
    f["sent_swing_max_abs"] = float(np.max(np.abs(d))) if len(d) else 0.0
    f["sent_sign_flips_per100"] = (
        100.0 * float(np.sum(np.diff(np.sign(comps)) != 0)) / n_s)
    # trajectory: resample the contour so talks of different length compare
    contour = np.interp(np.linspace(0, 1, CONTOUR_N),
                        np.linspace(0, 1, n_s), comps)
    for i, v in enumerate(contour):
        f[f"sent_contour_{i:02d}"] = float(v)
    f["sent_trend_slope"] = float(
        np.polyfit(np.linspace(0, 1, n_s), comps, 1)[0])
    f["sent_open_minus_close"] = float(comps[:max(1, n_s // 10)].mean()
                                       - comps[-max(1, n_s // 10):].mean())

    # 6. rhetoric and pacing
    f["rhet_question_per100sent"] = 100.0 * sum(s.rstrip().endswith("?")
                                                for s in sents) / n_s
    f["rhet_exclaim_per100sent"] = 100.0 * sum(s.rstrip().endswith("!")
                                               for s in sents) / n_s
    f["rhet_you_and_question"] = (f["disc_pron_second_per1k"]
                                  * f["rhet_question_per100sent"] / 100.0)
    f["pace_words_per_sec"] = n_w / duration_sec if duration_sec else np.nan
    f["pace_sents_per_min"] = 60.0 * n_s / duration_sec if duration_sec else np.nan
    f["meta_n_words"] = float(n_w)
    f["meta_n_sentences"] = float(n_s)
    return f


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    src = PROC / "ted_engagement_dataset.csv"
    if not src.exists():
        raise SystemExit(f"missing {src}; run phase 1 first")
    df = pd.read_csv(src)
    vader = SentimentIntensityAnalyzer()

    rows, reaction_rows, dropped = [], [], []
    for _, r in df.iterrows():
        raw = str(r["transcript"]) if pd.notna(r["transcript"]) else ""
        clean = strip_markers(raw)
        f = features(clean, float(r["duration_sec"]), vader)
        if not f:
            dropped.append(r["talk_id"])
            continue
        f["talk_id"] = r["talk_id"]
        rows.append(f)

        n_w = max(len(WORD.findall(clean)), 1)
        rr = {"talk_id": r["talk_id"]}
        for name, pat in REACTION.items():
            c = len(re.findall(pat, raw, flags=re.I))
            rr[f"leak_{name}_count"] = float(c)
            rr[f"leak_{name}_per1k"] = 1000.0 * c / n_w
        rr["leak_total_markers"] = float(len(PAREN.findall(raw)))
        reaction_rows.append(rr)

    feats = pd.DataFrame(rows)
    leaks = pd.DataFrame(reaction_rows)
    fcols = [c for c in feats.columns if c != "talk_id"]

    feats.to_csv(PROC / "text_features.csv", index=False)
    leaks.to_csv(PROC / "text_leakage_features.csv", index=False)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "talks_in": int(len(df)),
        "talks_featurised": int(len(feats)),
        "dropped_too_short": dropped,
        "n_linguistic_features": len(fcols),
        "n_leakage_features": int(len(leaks.columns) - 1),
        "markers_stripped_before_featurisation": True,
        "feature_families": {
            "readability": len([c for c in fcols if c.startswith("read_")]),
            "lexical": len([c for c in fcols if c.startswith("lex_")]),
            "syntactic": len([c for c in fcols if c.startswith("syn_")]),
            "discourse": len([c for c in fcols if c.startswith("disc_")]),
            "sentiment": len([c for c in fcols if c.startswith("sent_")]),
            "rhetoric_pacing": len([c for c in fcols
                                    if c.startswith(("rhet_", "pace_"))]),
            "meta": len([c for c in fcols if c.startswith("meta_")]),
        },
        "nan_columns": {c: int(feats[c].isna().sum())
                        for c in fcols if feats[c].isna().any()},
    }
    (OUT / "text_feature_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"talks featurised : {len(feats)} / {len(df)}"
          f"  (dropped {len(dropped)} too short)")
    print(f"linguistic features: {len(fcols)}")
    for k, v in summary["feature_families"].items():
        print(f"  {k:<18} {v}")
    print(f"leakage features   : {summary['n_leakage_features']} "
          f"(kept separate, NOT part of the linguistic set)")
    if summary["nan_columns"]:
        print(f"  columns with NaNs: {summary['nan_columns']}")
    print(f"\nwrote {(PROC / 'text_features.csv').relative_to(ROOT)}")
    print(f"wrote {(PROC / 'text_leakage_features.csv').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
