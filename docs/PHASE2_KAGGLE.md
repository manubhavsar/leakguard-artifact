# Phase 2 — running acoustic extraction on Kaggle

Extracts 88 eGeMAPSv02 functionals per TED-LIUM segment. Audio is streamed and
discarded; only the feature matrix comes home. Rationale in
[DECISIONS.md](DECISIONS.md) (D1, D2).

## Cost, measured

openSMILE throughput was benchmarked locally on a 6.1 s signal (TED-LIUM's mean
segment length):

| | |
|---|---|
| warm | 78 ms/segment |
| first call per worker process | ~410 ms (lazy init, paid once) |
| 270,323 segments | 5.9 core-hours |
| on 4 Kaggle cores | **~1.5 h** |
| download at Kaggle bandwidth | ~15–30 min |
| **total** | **~2 h, inside one 12 h session** |

Compare with local: ~7 h of downloading alone (D1).

## Setup

**1. Add the HF token as a Kaggle secret.** In the notebook: *Add-ons →
Secrets → Add secret*, name it exactly `HF_TOKEN`, paste the token you generated
after rotating. Do not paste it into a cell, into chat, or into this repo.

**2. Notebook settings.** Accelerator: **None** (openSMILE is CPU-only; a GPU
wastes your weekly quota). Internet: **on**. Persistence: on, so shards survive a
restart.

**3. Install and fetch the script.** First cell:

```bash
!pip install -q opensmile soundfile huggingface_hub pyarrow pandas
```

Then paste `scripts/phase2_extract_acoustic.py` into a cell, or upload it as a
notebook dataset — keep it identical to the repo copy so the run is reproducible.

**4. Smoke test before the full run.**

```bash
!LIMIT_FILES=2 python phase2_extract_acoustic.py
```

Check that segments come out non-zero, `errors` is 0 or near it, and the feature
columns look like eGeMAPS names (`F0semitoneFrom27.5Hz_sma3nz_amean`, …). The
audio-column decode is the part not yet verified against real TED-LIUM parquet,
so this step matters — if `errors` is high, the `decode()` path needs adjusting
to whatever the mirror actually stores.

**5. Full run.**

```bash
!python phase2_extract_acoustic.py
```

Progress prints an ETA per shard. If the session dies, rerun the same command —
completed shards are skipped.

**6. Bring home two files only.**

- `acoustic/tedlium_segment_features.parquet` (~95 MB expected)
- `acoustic/extraction_summary.json`

Leave the audio and the per-shard files behind. Put both in `data/processed/`
locally.

## What comes back

One row per segment: 88 eGeMAPS functionals plus `segment_id`, `talk_id`,
`duration_sec`, `sample_rate`, `n_words`, `words_per_sec`, `split`, `error`.

Per-segment rather than talk-level **on purpose** — talk-level aggregation
(means, variability, contours) can then be redefined offline as often as needed
without another download. Pacing is left as raw `n_words` and `duration_sec` so
the definition is not baked in at extraction time.

## Checks to run on the returned file

Before any modelling:

- `segments_failed` should be a negligible share of `segments_total`
- `distinct_talks` should be close to 2,396
- talks joining the canonical dataset should be ~1,854 — anything much lower
  means the `talk_id` spelling drifted from `speaker_id` and the join needs
  re-checking against `outputs/phase1/audio_join_verification.csv`
- `total_audio_hours` should land near 452

> **Update.** Extraction ultimately ran locally, unattended — see
> [DECISIONS.md](DECISIONS.md) D1a. This guide remains the fallback and the
> script runs on Kaggle unmodified.
