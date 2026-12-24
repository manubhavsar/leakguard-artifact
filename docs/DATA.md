# Data sources — status and rules

Everything in this file is backed by a script in `scripts/` and an output in
`outputs/phase0/`. Nothing here is estimated or recalled.

## Hard rules

1. **The engagement label never comes from a feature this project computes.**
   It comes from TED viewer rating counts — annotations left by ted.com visitors,
   recorded before this project existed.
2. **No synthetic, mock, templated or placeholder data, anywhere, ever.** If a
   real source cannot be obtained, the pipeline stops and says so. Scripts raise
   rather than fall back.
3. **Text and audio must describe the same talks.** A feature set that cannot be
   traced back to a talk id present in the label table does not enter the model.

## Label source — OBTAINED

| | |
|---|---|
| File | `data/raw/ted_ratings_index.csv` |
| Origin | `ROC-HCI/tedanalytics`, University of Rochester |
| Access | public, no authentication |
| Provenance | crawled from ted.com by the dataset authors; used in Tanveer et al. (arXiv:1906.03940, arXiv:1905.08392) |
| Contents | per-talk counts for 14 viewer rating categories, total ratings, total views, talk age in days, video length, transcript word count |
| Rows | 2,480 in file; 2,478 parsed (2 rows malformed — unescaped quotes at source lines 704 and 841); 2,382 after filtering |

Supporting file `data/raw/ted_talk_metadata.csv` (same origin) supplies speaker
name, headline, event and publication date, which is what makes a join to audio
possible at all.

SHA-256 checksums for both files: `outputs/phase0/label_source_manifest.json`.

### Why these labels are not circular

The old version of this project computed a label from a formula over lexical and
acoustic features, then trained on those same features. Here the label is a count
of how many human viewers pressed "Fascinating", "Confusing", and so on. No
feature computed by this repo participates in forming it.

### Why raw counts are not used directly

Rating counts scale with popularity, so a raw count partly measures audience
size, not audience response. Measured on our own data
(`outputs/phase0/confound_check.csv`, mean |r| over the 14 categories):

| | vs total views | vs talk age |
|---|---|---|
| raw counts | 0.568 | 0.151 |
| proportions of total ratings | **0.086** | 0.150 |

Converting each count to a proportion of that talk's total ratings removes most
of the popularity confound. This reproduces the same correction reported in
arXiv:1905.08392 (they report 0.56 → −0.03 using signed means; we report mean
absolute values, hence 0.086 rather than a near-zero signed figure).

Residual correlation with talk age (~0.15) is **not** removed by this step and is
an open item — see `outputs/phase0/label_characterization.json`.

> **Phase 1 update.** The audio block below is RESOLVED. `LIUM/tedlium` was not
> merely gated — it has been removed from the Hub entirely (404 even with a valid
> token). Matched audio now comes from an ungated release-3 mirror,
> `sanchit-gandhi/tedlium-data`, and the talk↔audio join has been verified
> against transcript text rather than assumed. See [PHASE1.md](PHASE1.md).

## Matched audio source — original phase 0 finding (superseded)

Matched audio for the same talks means TED-LIUM 3: 2,351 TED talks, 452 hours,
16 kHz, with aligned transcripts.

Probe results (`outputs/phase0/source_availability.json`):

| Source | Result |
|---|---|
| HuggingFace `LIUM/tedlium` | HTTP 401 — gated |
| OpenSLR SLR51 (TED-LIUM 3) | delisted |
| OpenSLR SLR19 (TED-LIUM 2) | delisted |
| OpenSLR SLR7 (TED-LIUM 1) | delisted |
| `openslr.trmal.net` mirror | delisted |
| HuggingFace `openslr/librispeech_asr` (control) | HTTP 200 |

The control returning 200 while `LIUM/tedlium` returns 401 establishes that the
401 is licence gating, not a network fault.

**Unblocking requires a person, not a script:** a HuggingFace account must accept
the TED-LIUM CC BY-NC-ND 3.0 terms at
<https://huggingface.co/datasets/LIUM/tedlium>, then export a read token as
`HF_TOKEN`. Accepting a licence on someone's behalf is not something this repo
automates.

Until that happens, the audio half of the system has no data, and **no substitute
corpus may be used**. Pairing these labels with a different corpus of speech is
precisely the error that sank the previous version.

## Join path to audio

`Video_ID` (TED numeric id) → `Title` → `headline` in the metadata file →
`speaker_name` + publication year → `SpeakerName_YYYY`, which is the TED-LIUM id
format.

2,371 of 2,382 scored talks resolve to a speaker+year key
(`outputs/phase0/label_characterization.json`). That is an **upper bound** on the
audio join, not a prediction of it. TED-LIUM 3 holds 2,351 talks in total and its
id spellings have not been inspected, so the real intersection is unknown and
must be measured — not guessed — once access exists.
