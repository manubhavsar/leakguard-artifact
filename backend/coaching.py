#!/usr/bin/env python3
"""Grounded coaching feedback: rules make the claims, an LLM only phrases them.

The design point. A free-form LLM asked to "give presentation feedback" will
assert things the features do not support, and there is no way to check it after
the fact. So the claims here are derived by RULE from feature percentiles against
a reference distribution of 1,854/2,047 real recorded presentations, and the LLM
is given those claims and asked only to write them up. Every sentence of advice
therefore traces to a number, and the check in verify() is meaningful rather than
decorative.

This mirrors how the LLM is used as a measurement instrument elsewhere in the
project (scripts/phase4_*): the model is never the source of a fact.

Two reference distributions, two categories of claim:
  language  70 text-derived features (readability, vocabulary, structure,
            sentiment, rhetoric), always available from a transcript alone.
  speech    a curated, interpretable subset of the 174-column acoustic
            reference used to train the fused model (backend/train_fused.py).
            Only available when real openSMILE features were extracted from
            uploaded audio with enough usable segments to be reliable
            (backend/audio_features.py) -- never estimated or guessed.

If no LLM is configured the rule text is returned as-is. The system degrades to
plainer prose, never to unsupported claims.
"""
from __future__ import annotations

import json
import os
import pathlib
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

# (feature, friendly name, unit, "high is good"?, explanation)
LANGUAGE_RULES = [
    ("pace_words_per_sec", "speaking rate", "words/sec", None,
     "How many words you say per second, averaged across the whole talk. "
     "Too fast and listeners lose the thread; too slow and attention drifts. "
     "There is no single correct rate -- it depends on content density -- "
     "which is why this is scored against the range other presenters use, "
     "not a fixed target."),
    ("sent_swing_mean_abs", "emotional variation", "", True,
     "How much the emotional tone of your language shifts from one sentence "
     "to the next, measured by a sentiment model. Talks that stay perfectly "
     "even in tone throughout tend to read as flat; some swing signals "
     "narrative shape -- setting up a problem, then resolving it."),
    ("rhet_question_per100sent", "rhetorical questions", "per 100 sentences", True,
     "How often you ask a question rather than state a fact, per 100 "
     "sentences. Questions invite the audience to think along with you "
     "rather than just receive information."),
    ("read_flesch_ease", "plain-language score", "", True,
     "The Flesch Reading Ease score: shorter sentences and shorter words "
     "score higher. A high score means your language is accessible to a "
     "general audience rather than requiring specialist vocabulary."),
    ("lex_ttr", "vocabulary variety", "", None,
     "The ratio of unique words to total words. High variety can signal a "
     "rich vocabulary, but very high values can also mean the talk jumps "
     "between topics without settling, so this cuts both ways."),
    ("syn_sent_len_mean", "sentence length", "words", None,
     "Average words per sentence. Short sentences are easier to follow "
     "when spoken aloud; long ones can carry more nuance but risk losing "
     "the listener before the verb arrives."),
    ("disc_pron_second_per1k", "audience address ('you')", "per 1k words", True,
     "How often you say 'you' or 'your', per 1,000 words. Directly "
     "addressing the audience is one of the most consistent markers of "
     "talks that hold attention -- it turns a monologue into something "
     "that feels like it's being said to the listener specifically."),
    ("disc_hedge_per1k", "hedging", "per 1k words", False,
     "How often you use words like 'maybe', 'perhaps', 'sort of', or "
     "'I think' -- language that softens a claim, per 1,000 words. Some "
     "hedging is natural; a lot of it can read as uncertainty about your "
     "own material."),
    ("read_gunning_fog", "reading grade level", "grade", False,
     "The Gunning Fog index: roughly, the years of education needed to "
     "follow the language on first hearing. Lower is more accessible."),
    ("lex_mean_word_len", "average word length", "characters", False,
     "Average length of the words you use. Longer average word length "
     "tracks with more formal or technical vocabulary, which can distance "
     "a general audience."),
    ("sent_pos_ratio", "positive framing", "share of sentences", None,
     "The share of sentences with clearly positive sentiment. Not "
     "inherently good or bad -- depends on whether your subject calls for "
     "an upbeat or a serious register."),
    ("rhet_exclaim_per100sent", "emphatic delivery", "per 100 sentences", None,
     "How often a sentence is marked as emphatic (an exclamation), per 100 "
     "sentences. Used sparingly it draws attention to a key point; used "
     "often it can read as overstated."),
    ("syn_comma_per_sent", "clause complexity", "commas/sentence", False,
     "Average commas per sentence, a rough proxy for how many clauses "
     "you pack into one sentence. Higher values track with more complex, "
     "harder-to-follow sentence structure when heard rather than read."),
    ("lex_hapax_ratio", "one-off word usage", "share of vocabulary", None,
     "The share of your vocabulary used exactly once. High values mean "
     "you rarely repeat key terms, which can make it harder for an "
     "audience to latch onto a central idea."),
]

# Curated, interpretable subset of the 174-column acoustic reference. Column
# names must match data/processed/acoustic_features.csv exactly -- verified,
# not guessed, before this list was written.
SPEECH_RULES = [
    ("F0semitoneFrom27.5Hz_sma3nz_amean_mean", "average pitch", "semitones", None,
     "Your average vocal pitch across the talk. There is no universally "
     "'better' pitch -- this is scored against the range other presenters "
     "in the reference set use, not a fixed target."),
    ("F0semitoneFrom27.5Hz_sma3nz_stddevNorm_mean", "pitch variability", "", True,
     "How much your pitch moves up and down as you speak. A voice that "
     "stays flat can read as monotone; too much variation can read as "
     "erratic. This is the single acoustic measure most associated with "
     "perceived expressiveness in speech research."),
    ("loudness_sma3_amean_mean", "vocal energy", "", None,
     "Your average loudness/vocal energy across the talk, as measured "
     "directly from the audio."),
    ("loudness_sma3_stddevNorm_mean", "loudness variability", "", True,
     "How much your volume varies. Some dynamic range -- getting quieter "
     "for an aside, louder for emphasis -- is a recognised delivery "
     "technique; a perfectly flat volume can read as disengaged."),
    ("jitterLocal_sma3nz_amean_mean", "voice steadiness", "", False,
     "Jitter: small, involuntary variations in the timing of your vocal "
     "cord vibrations. Higher values are associated with vocal strain or "
     "fatigue, not with expressiveness."),
    ("shimmerLocaldB_sma3nz_amean_mean", "voice quality", "dB", False,
     "Shimmer: small variations in the loudness of individual vocal cord "
     "cycles. Like jitter, this tracks voice quality/strain rather than "
     "delivery style."),
    ("HNRdBACF_sma3nz_amean_mean", "voice clarity", "dB", True,
     "Harmonics-to-noise ratio: how clean versus breathy/noisy your voice "
     "sounds. Higher generally reads as a clearer, more resonant voice."),
    ("VoicedSegmentsPerSec_mean", "speech rhythm", "segments/sec", None,
     "How many distinct bursts of speech you produce per second -- a "
     "proxy for rhythm and pacing that comes directly from the audio "
     "rather than from word count."),
    ("MeanVoicedSegmentLengthSec_mean", "phrase length", "seconds", None,
     "The average length of a continuous stretch of speech before a "
     "pause. Very short phrases can sound clipped; very long ones can "
     "sound like you're not giving the audience room to absorb a point."),
    ("equivalentSoundLevel_dBp_mean", "overall volume", "dB", None,
     "Your overall sound level for the recording. Affected by microphone "
     "distance and recording setup as well as delivery, so read this one "
     "with that caveat in mind."),
]

BANDS = [(0, 10, "far below"), (10, 25, "below"), (25, 75, "typical"),
         (75, 90, "above"), (90, 101, "far above")]


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }".replace(" ", "")


@dataclass
class Claim:
    feature: str
    name: str
    category: str          # "language" | "speech"
    value: float
    percentile: float
    band: str
    verdict: str          # "strength" | "watch" | "neutral"
    statement: str        # the grounded sentence
    explain: str           # plain-English explanation for click-to-expand


def _band(p: float) -> str:
    for lo, hi, name in BANDS:
        if lo <= p < hi:
            return name
    return "typical"


class Coach:
    """Percentile lookup against real reference distributions, then rule-derived
    claims. Never invents a comparison it cannot back with data."""

    def __init__(self, text_reference: pd.DataFrame | None = None,
                audio_reference: pd.DataFrame | None = None):
        if text_reference is None:
            f = PROC / "text_features.csv"
            if not f.exists():
                raise SystemExit(
                    f"missing {f}. The coach needs the reference distribution "
                    "built by scripts/phase3_extract_text_features.py; it must "
                    "not invent one.")
            text_reference = pd.read_csv(f)
        self.ref = text_reference

        self.audio_ref = audio_reference
        if self.audio_ref is None:
            f = PROC / "acoustic_features.csv"
            if f.exists():
                self.audio_ref = pd.read_csv(f)

    def _percentile(self, ref: pd.DataFrame, feature: str, value: float) -> float:
        col = ref[feature].dropna()
        return float((col < value).mean() * 100)

    def _claims_from(self, rules, ref, feats: dict, category: str) -> list[Claim]:
        out = []
        for key, name, unit, high_good, explain in rules:
            if key not in feats or feats[key] is None or ref is None or key not in ref:
                continue
            v = feats[key]
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if v != v:  # NaN
                continue
            p = self._percentile(ref, key, v)
            band = _band(p)
            extreme = p < 10 or p >= 90
            if high_good is None:
                verdict = "watch" if extreme else "neutral"
            elif extreme:
                verdict = "strength" if (p >= 90) == bool(high_good) else "watch"
            else:
                verdict = "neutral"
            u = f" {unit}" if unit else ""
            out.append(Claim(
                feature=key, name=name, category=category, value=round(v, 3),
                percentile=round(p, 1), band=band, verdict=verdict,
                explain=explain,
                statement=(
                    f"Your {name} is {v:.2f}{u}, which is "
                    + ("typical for presentations in our reference set" if band == "typical"
                       else f"{band} the typical presentation")
                    + f" ({_ordinal(int(round(p)))} percentile).")))
        return out

    def claims(self, feats: dict, audio_feats: dict | None = None) -> list[Claim]:
        out = self._claims_from(LANGUAGE_RULES, self.ref, feats, "language")
        if audio_feats:
            out += self._claims_from(SPEECH_RULES, self.audio_ref, audio_feats,
                                     "speech")
        return out

    # -------- the LLM step: phrasing only --------
    def _call_llm(self, prompt: str, provider: str, model: str,
                  temperature: float) -> tuple[str | None, str]:
        try:
            from openai import OpenAI
            if provider == "ollama":
                client = OpenAI(api_key="ollama",
                                base_url="http://localhost:11434/v1")
            else:
                key = os.environ.get("GROQ_API_KEY", "")
                client = OpenAI(api_key=key,
                                base_url="https://api.groq.com/openai/v1")
            r = client.chat.completions.create(
                model=model, temperature=temperature, max_tokens=400,
                messages=[{"role": "user", "content": prompt}])
            return (r.choices[0].message.content or "").strip(), f"{provider}:{model}"
        except Exception as exc:  # noqa: BLE001
            return None, f"unavailable ({type(exc).__name__})"

    @staticmethod
    def _fallback_summary(claims: list[Claim], level: str) -> str:
        """A narrative built entirely from the rule layer, no LLM at all.
        Used when the LLM cannot produce a verified narrative even after a
        retry -- this is always fully grounded because it does not paraphrase,
        it just assembles the claims directly."""
        strengths = [c for c in claims if c.verdict == "strength"]
        watch = [c for c in claims if c.verdict == "watch"]
        parts = [f"Predicted engagement: {level}."]
        if strengths:
            names = ", ".join(c.name for c in strengths[:3])
            parts.append(f"Notable strengths: {names}.")
        if watch:
            names = ", ".join(c.name for c in watch[:3])
            parts.append(f"Worth reviewing: {names}.")
        if not strengths and not watch:
            parts.append("Your measured signals are within the typical range "
                         "for presentations in the reference set.")
        return " ".join(parts)

    def narrate(self, claims: list[Claim], level: str, moments: list[dict] | None = None,
                provider: str = "ollama", model: str = "llama3:latest") -> dict:
        grounded = [c.statement for c in claims]
        moment_lines = ""
        if moments:
            moment_lines = (
                "\n\nActual moments from this presentation (quoted directly, "
                "with their timestamp) you may reference for specificity:\n"
                + "\n".join(f'- at {m["start"]:.0f}s: "{m["quote"]}" ({m["reason"]})'
                            for m in moments))

        def build_prompt(extra: str = "") -> str:
            return (
                "You are a presentation coach. Below are MEASURED facts about a "
                "recorded presentation, each derived from a percentile against a "
                "reference set of real presentations, plus a predicted engagement "
                "level, and optionally a few real quoted moments from the talk.\n\n"
                "Write 3-4 sentences of encouraging, concrete advice. Where natural, "
                "reference ONE of the quoted moments by what was said, to make the "
                "feedback feel specific to this talk rather than generic.\n\n"
                "STRICT RULES:\n"
                "- Use ONLY the facts and quotes given. Do not introduce any other "
                "observation.\n"
                "- Do not invent numbers. Do not mention anything not listed.\n"
                "- Do not contradict the predicted engagement level.\n"
                "- Do not invent or alter any quote -- use the exact wording given.\n"
                + extra +
                f"\n\nPredicted engagement level: {level}\n\n"
                "Measured facts:\n" + "\n".join(f"- {s}" for s in grounded)
                + moment_lines)

        text, used = self._call_llm(build_prompt(), provider, model, temperature=0.4)
        ver = self.verify(text, claims, level, moments)

        if text and not ver["passes"]:
            # one retry, told explicitly what it got wrong -- cheap, and often
            # enough to fix a single stray invented number
            retry_note = (f"\n\nYour previous attempt included figures not in "
                          f"the measured facts: {ver['unsupported_numbers']}. "
                          "Do not include any number that is not explicitly "
                          "listed above.")
            text2, used2 = self._call_llm(build_prompt(retry_note), provider,
                                          model, temperature=0.2)
            ver2 = self.verify(text2, claims, level, moments)
            if text2 and ver2["passes"]:
                text, used, ver = text2, used2, ver2
            else:
                # still not clean: fall back to a narrative that CANNOT be
                # unverified, rather than show a warning badge on bad prose
                text = self._fallback_summary(claims, level)
                used = f"{used} (fell back to rule-based summary after retry)"
                ver = self.verify(text, claims, level, moments)
        elif not text:
            text = self._fallback_summary(claims, level)
            ver = self.verify(text, claims, level, moments)

        return {"narrative": text, "model": used,
                "grounded_claims": grounded, "prompt_facts": len(grounded),
                "_verification": ver}

    # -------- hallucination check --------
    @staticmethod
    def verify(narrative: str | None, claims: list[Claim], level: str,
              moments: list[dict] | None = None) -> dict:
        """Does the narrative stay inside the facts it was given?

        Two checks that can actually fail: every number in the prose should
        appear in the claims (or be a timestamp from a real quoted moment),
        and the stated engagement level should match the model's. This is why
        the claims are rule-derived — without them there would be nothing to
        verify against.
        """
        if not narrative:
            return {"checked": False, "reason": "no narrative generated"}
        import re
        allowed = set()
        for c in claims:
            allowed.add(f"{c.value:.2f}")
            allowed.add(f"{c.value:.1f}")
            allowed.add(str(int(round(c.percentile))))
            allowed.add(f"{c.percentile:.0f}")
        for m in (moments or []):
            for key in ("start", "end"):
                t = m.get(key)
                if t is None:
                    continue
                allowed.add(str(int(round(t))))
                allowed.add(f"{t:.0f}")
                allowed.add(f"{t:.1f}")
        nums = re.findall(r"\d+\.?\d*", narrative)
        unsupported = [n for n in nums if n not in allowed
                       and n.rstrip("0").rstrip(".") not in
                       {a.rstrip("0").rstrip(".") for a in allowed}]
        levels = {"low", "medium", "high"}
        mentioned = {w for w in re.findall(r"[a-z]+", narrative.lower())
                     if w in levels}
        level_ok = (not mentioned) or (level.lower() in mentioned)
        return {
            "checked": True,
            "unsupported_numbers": unsupported,
            "n_unsupported": len(unsupported),
            "engagement_level_consistent": bool(level_ok),
            "passes": len(unsupported) == 0 and level_ok,
        }

    def report(self, feats: dict, level: str, audio_feats: dict | None = None,
              moments: list[dict] | None = None, **kw) -> dict:
        cl = self.claims(feats, audio_feats)
        nar = self.narrate(cl, level, moments=moments, **kw)
        ver = nar.pop("_verification")
        return {
            "engagement_level": level,
            "claims": [asdict(c) for c in cl],
            "strengths": [c.name for c in cl if c.verdict == "strength"],
            "watch": [c.name for c in cl if c.verdict == "watch"],
            "narrative": nar["narrative"],
            "narrative_model": nar["model"],
            "verification": ver,
        }


if __name__ == "__main__":
    import sys
    coach = Coach()
    row = coach.ref.iloc[0].to_dict()
    rep = coach.report(row, "Medium")
    print(json.dumps({k: v for k, v in rep.items() if k != "claims"}, indent=2))
    print("\nclaims:")
    for c in rep["claims"]:
        print(f"  [{c['category']:<8} {c['verdict']:<8}] {c['statement']}")
    sys.exit(0)
