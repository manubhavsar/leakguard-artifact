# Phase 1 — dataset and labels

Every number here is produced by a script in `scripts/` and written to
`outputs/phase1/`. Nothing is estimated.

Reproduce:

```bash
./.venv/bin/python scripts/phase1_fetch_text_sources.py
```

```bash
HF_TOKEN=... ./.venv/bin/python scripts/phase1_probe_audio_coverage.py
```

```bash
./.venv/bin/python scripts/phase1_build_dataset.py
```

```bash
HF_TOKEN=... ./.venv/bin/python scripts/phase1_verify_audio_join.py
```

```bash
./.venv/bin/python scripts/phase1_build_dataset.py
```

The build script runs twice by design: the first pass produces the transcripts
the verifier needs, the second pass consumes the verified join. It is idempotent
— labels are identical across both passes.

## Result

**1,854 talks with a transcript, verified matched audio, and one externally
sourced engagement label.** 2,047 talks have transcript + label; 1,854 of those
also have audio.

## Source decisions

### Labels and transcripts: Kaggle content, non-Kaggle provenance argument

The rating data is the `rounakbanik/ted-talks` scrape of ted.com (frozen
21 Sep 2017) — the same source behind Kerz et al. (WASSA 2021) and equivalent to
the crawl behind Tanveer et al. (2019).

Kaggle-hosted data draws specific reviewer scepticism, and recent evidence
justifies it: a 2026 BMC Medicine study found widely reused Kaggle datasets with
no record of when, where, why or how the data were collected, propagating across
125 downstream clinical-prediction papers; Kaggle removed a heavily used stroke
dataset in July 2026 over copyright. NeurIPS's datasets track now mandates
persistent hosting and structured provenance metadata.

Rather than assert the file is fine, we tested it. The rating counts were
cross-validated against a **second, independently produced crawl** (ROC-HCI /
tedanalytics, released with Tanveer et al.):

| | |
|---|---|
| talks matched by title | 2,454 |
| mean Pearson *r* across the 14 rating shares | **0.9990** |
| weakest category | Inspiring, *r* = 0.9949 |

Two independent crawls agreeing to *r* = 0.999 is a far stronger provenance
claim than either source alone, and it is a checkable one. The paper should cite
the ted.com ratings as the source, note both crawls, and report this figure.

### Audio: TED-LIUM 3, not scraped TED downloads

The earlier plan was to pull audio from TED's own download links. TED-LIUM
release 3 is strictly better: peer-reviewed and citable (Hernandez et al.,
SPECOM 2018), redistributable for research under CC BY-NC-ND 3.0, already
16 kHz and segmented, and it covers 2,396 talks — more than any scraping run
would yield, with no terms-of-use exposure and no rate limiting.

Access note: the canonical `LIUM/tedlium` repo is **gone** from HuggingFace (404
with a valid token). We use `sanchit-gandhi/tedlium-data`, an ungated mirror of
the same release, 52.7 GB across 107 parquet files, 270,323 segments, 2,396
distinct talks (2,351 train / 29 validation / 16 test — matching the published
release-3 figure).

No audio has been downloaded yet. Both probes read **only** the `speaker_id` and
`text` columns over HTTP range requests, because parquet is columnar. Bulk audio
download is a phase 2 cost, estimated below.

## Label construction

### 1. Filtering

```
2550  talks in ted_main.csv
2492  after single-speaker only
2129  after dropping music/dance/performance tags
2050  after transcript >= 450 words        (Tanveer et al. threshold)
2047  after >= 100 viewer ratings
```

### 2. Normalisation — tested, not assumed

Two published normalisations were compared on our own data, mean |r| of the 14
categories against popularity:

| | vs total views | vs talk age |
|---|---|---|
| raw counts | 0.545 | 0.143 |
| per million views (Kerz et al.) | **0.073** | 0.235 |
| share of that talk's ratings (Tanveer et al.) | 0.085 | **0.144** |

Per-million-views wins on views but is markedly *worse* on talk age, because
older talks accrue a different ratings-per-view rate. Selecting on views alone
would have hidden that. We select on the mean of both confounds, which picks
**share of ratings**. It is also the more interpretable choice: the composite
lands in [−1, 1] and reads as "net positive share of viewer reactions".

### 3. Composite

Positive − negative over the normalised ratings, following the valence split of
Weninger, Staudt & Schuller (2013):

- **positive** — Fascinating, Inspiring, Jaw-dropping, Funny, Beautiful, Courageous, Ingenious, Persuasive
- **negative** — Confusing, Longwinded, Unconvincing, Obnoxious, OK
- **excluded** — Informative

*Informative* is excluded deliberately: it judges content utility, not whether
the audience stayed engaged — a talk can be informative and dull. A variant
counting it as positive is saved as `composite_incl_informative` for sensitivity
analysis.

### 4. Debiasing

OLS of the composite on fame/format confounds; the residual becomes the label.

| term | coefficient |
|---|---|
| intercept | +0.416468 |
| log(duration_sec) | +0.03216941 |
| talk_age_days | −0.00002803 |
| speaker_prior_talks | +0.00450978 |
| **R²** | **0.019304** |

`speaker_prior_talks` counts only talks by the same speaker published *before*
this one, so it measures how established the speaker was at publication.

R² = 0.019 is small **by design** — after share-normalisation these confounds
explain almost none of the remaining variance, which is evidence the
normalisation already did the heavy lifting, not evidence the regression failed.

**Honest caveat:** this step barely moves the correlation with views
(+0.1804 → +0.1793). A sensitivity variant that also residualises on log(views)
drives that to −0.0158 and is saved as `engagement_score_debiased_inclviews`
(Spearman 0.954 against the primary label). It is **not** the primary label,
because after share-normalisation the residual views correlation is plausibly a
real effect — talks audiences find compelling do get watched more — and removing
it would delete signal rather than bias. This is a judgement call and a
reasonable reviewer could push back; both labels exist so the choice can be
revisited without re-deriving anything.

### 5. Tertiles

| | threshold | n | share |
|---|---|---|---|
| Low | ≤ −0.061670 | 683 | 33.4% |
| Medium | ≤ +0.121395 | 682 | 33.3% |
| High | > +0.121395 | 682 | 33.3% |

## Audio join — verified, not assumed

Speaker+year matching alone produced **64 talks sharing 33 recordings**: a
speaker with two talks in one year had both claiming the same audio, so at least
one pairing in each pair was wrong. Undetected, this would have fed transcripts
to the wrong audio throughout every multimodal result.

Fixed by verifying each candidate against TED-LIUM's own transcript text
(Jaccard over content words, one-to-one enforced):

| | |
|---|---|
| had a speaker+year candidate | 1,865 |
| **accepted after verification** | **1,854** |
| rejected | 11 |
| accepted similarity — mean / min / p05 | 0.886 / 0.421 / 0.804 |
| rejected similarity — mean | 0.153 |
| mean margin over runner-up | 0.864 |
| duplicate audio assignments remaining | **0** |

The accept/reject distributions are cleanly bimodal (≈0.89 vs ≈0.15) with the
0.30 floor in an empty gap, so the threshold is not doing delicate work.

### Missingness

Chi-square of engagement label × has-audio: χ² = 5.880, dof = 2, **p = 0.0529**.

Independent at α = 0.05, but only just. High-engagement talks are slightly more
likely to lack audio (79 text-only, vs 54 Low / 60 Medium). Worth a limitations
sentence; not worth discarding data over.

## Face validity

Sorting by the final label puts the NSA's Richard Ledgett responding to Snowden
and Daniel Libeskind's "17 words" at the bottom, and Blaise Agüera y Arcas's
PhotoSynth demo at the top. That is the expected ordering for a measure of
audience reaction, and it was not tuned for.

## Canonical output

`data/processed/ted_engagement_dataset.csv` — 2,047 rows × 33 columns, one row
per talk: `talk_id, title, speaker, transcript, tedlium_talk_id,
audio_n_segments, engagement_label, raw_composite_score,
engagement_score_debiased, engagement_score_debiased_inclviews,
composite_incl_informative, views, comments, duration_sec, publish_date,
film_year, speaker_prior_talks, total_ratings, n_words` plus the 14 raw rating
counts.

This is the single source of truth both pipelines train from. Rows where
`tedlium_talk_id` is null are text-only and must be excluded from any multimodal
experiment.
