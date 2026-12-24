# Phase 3 — text pipeline and the leakage audit

All numbers from `scripts/phase3_leakage_audit.py`, saved to
`outputs/phase3/leakage_audit.json` and `.csv`.

Protocol: stratified 5-fold CV **grouped by speaker**, seed 42, mean ± std.
`StandardScaler` sits inside a `Pipeline` so no preprocessing statistic crosses a
fold boundary.
2,045 talks (2 dropped as too short), 70 linguistic features.

## A leakage channel we found in the transcripts

TED transcripts embed audience reactions as parenthetical markers. Counted
across the corpus:

| marker | occurrences | talks containing it |
|---|---|---|
| (Laughter) | 7,604 | 1,491 / 2,047 |
| (Applause) | 4,185 | 1,949 / 2,047 |

Their correlation with the engagement label — Spearman **+0.34** for applause,
**+0.19** for laughter — is not surprising, because these markers *are* the
audience response, transcribed into the model's input.

Any TED-based engagement work that featurises raw transcript text inherits this
silently. We strip every parenthetical before computing linguistic features and
keep the reaction counts in a separate file, so their effect can be measured
rather than absorbed.

## Feature set

70 features, all from open tools. LIWC is deliberately avoided — it is
proprietary, and the pipeline has to stay reproducible.

| family | n |
|---|---|
| readability (Flesch, F-K, Fog, SMOG, ARI, difficult-word rate) | 6 |
| lexical richness (TTR, Guiraud, hapax, word length, top-10 coverage) | 7 |
| syntactic proxies (sentence length mean/sd/max, comma rate, short/long ratios) | 6 |
| discourse markers (pronoun person, hedges, boosters, negation, cognition, causal, social, temporal, numeric, subordinators) | 13 |
| sentiment dynamics (VADER: level, spread, swings, sign flips, 20-point contour, trend) | 31 |
| rhetoric and pacing (question/exclamation density, words-per-sec, sentences-per-min) | 5 |
| meta (word and sentence counts) | 2 |

## The audit

Three conditions. Identical models, identical folds. Only the integrity of the
setup changes.

| condition | ensemble accuracy | vs honest |
|---|---|---|
| **A. honest** — speaker-disjoint folds | **0.4890 ± 0.0141** | — |
| **A2.** identical, speakers allowed to straddle folds | 0.4875 ± 0.0253 | −0.15 pp |
| **B.** + transcribed (Laughter)/(Applause) | 0.5149 ± 0.0132 | **+2.59 pp** |
| **C.** circular label, v1-style | 0.8832 ± 0.0123 | **+39.42 pp** |

### Speaker leakage: tested, and absent

213 speakers have more than one talk, covering 502 talks (24.5% of the corpus);
Hans Rosling alone has 9. With ordinary stratified folds those speakers sit in
train and test at once, so the model could score by recognising the speaker
rather than by reading their language.

Condition A therefore uses `StratifiedGroupKFold` grouped by speaker, and A2 runs
the identical setup without that constraint. The gap is **−0.15 pp** — speaker
identity contributes nothing measurable. Worth reporting as a passed check rather
than an assumed one, and it means the headline gap in C is not a speaker effect.

Majority-class baseline: 0.334. The honest model beats it by ~15 points, which
is a real but modest effect — the expected size for text-only prediction of
audience response.

### The result the paper leads with

Condition C rebuilds the label the way this project's withdrawn v1 built it: a
z-scored sum of lexical diversity, Flesch reading ease, sentiment swings, pacing
and question density — five quantities the model also reads as features. The
target becomes a function of the input.

That system reports **88.3% accuracy**.

Its label agrees with real audience engagement on **35.84% of talks**. Chance is
33.3%.

So a circular setup produces a headline number roughly double the honest one
while predicting something that is, to within 2.5 points of chance, unrelated to
whether audiences were actually engaged. The accuracy is real; the construct is
empty. That is the whole argument of the paper, priced on one dataset with
everything else held constant.

### Per-model detail

Condition C is also where model ranking inverts: logistic regression scores
highest (0.9350) because the circular label is a *linear* combination of
features, so the model that matches the leak's functional form wins. In the
honest condition all five models land within 0.005 of each other. A suspiciously
large spread between model families is itself a leakage smell.

## Positioning against prior work

Tanveer et al. (arXiv:1906.03940) report AUC 0.83 using text **+ prosody** on
per-category median splits. Our three-class task is not comparable to that, so we
also ran the nearest comparable setup — High vs Low, Medium dropped, ROC AUC:

| model | AUC | accuracy |
|---|---|---|
| ensemble soft vote | **0.7980 ± 0.0154** | 0.7089 |
| logistic regression | 0.7924 ± 0.0253 | 0.7170 |
| SVM (RBF) | 0.7832 ± 0.0152 | 0.7053 |

**0.798 text-only** against their 0.83 text+prosody. This is a positioning
reference, not a like-for-like comparison — different label construction,
different task. But it does mean the acoustic half has a plausible gap to close,
which is exactly what the phase 2 modality ablation is for.

## Caveats

- Honest accuracy of 0.4875 on three balanced classes is modest. That is the
  finding, not a failure — and it is the number the paper should report.
- Condition C's inflation depends on how the circular label is built. Ours
  reconstructs v1's described feature set; a different formula would give a
  different gap. The claim is that circularity inflates substantially, not that
  39.42 pp is a universal constant.
- All of the above is text-only. Nothing here uses audio yet.
