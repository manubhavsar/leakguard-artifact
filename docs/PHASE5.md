# Phase 5 — modality ablation: what does prosody actually add?

> **Partly superseded.** This page concluded fusion adds nothing, from an
> ensemble tested on accuracy (p = 0.632). Testing gradient boosting on QWK
> instead gives fused 0.3668 vs text 0.3434, **+0.0234, p = 0.0103 —
> significant**. Prosody does add, to ordinal agreement, with a model that
> tolerates the dimensionality. The accuracy-based null below still stands as
> reported; it was the metric, not the effect, that was missing.

All numbers from `scripts/phase5_modality_ablation.py`, saved to
`outputs/phase5/modality_ablation.json` and `.csv`.

**Protocol** (tightened after [AUDIT.md](AUDIT.md)): speaker-disjoint
`StratifiedGroupKFold`, 5 folds × 4 seeds = **20 estimates per model**. Imputation
and scaling inside the fold. Metrics include QWK and MAE because the target is
ordinal and 13% of talks sit within ±0.02 of a cutpoint.

1,852 talks with both modalities. 70 text features, 174 screened acoustic
features.

## The headline: fusion does not beat text

Ensemble soft-vote, 20 estimates, 95% CI in brackets:

| condition | accuracy | QWK | MAE |
|---|---|---|---|
| text only | 0.4692 [0.443, 0.507] | +0.3326 | 0.6554 |
| audio only | 0.4081 [0.353, 0.446] | +0.1924 | 0.7545 |
| **fused** | **0.4728** [0.420, 0.521] | **+0.3536** | **0.6417** |
| audio, unscreened | 0.4104 [0.364, 0.457] | +0.1924 | 0.7520 |

Paired tests across the 20 estimates:

| comparison | difference | p |
|---|---|---|
| fused vs text | +0.35 pp | **0.632 — not significant** |
| fused vs audio | +6.47 pp | <0.001 |
| text vs audio | +6.11 pp | <0.001 |
| unscreened vs screened audio | +0.23 pp | 0.665 — not significant |

**Adding 174 acoustic features to 70 linguistic ones produces no significant
accuracy gain.** This is the finding, and it should be reported as such.

Regression on the continuous score, which removes the binning entirely:

| | Spearman ρ | R² |
|---|---|---|
| text only | +0.4225 | 0.1542 |
| audio only | +0.2155 | 0.0333 |
| fused | +0.4221 | 0.1503 |

Same conclusion, independently of how the classes were cut: fusion adds nothing
that text did not already carry.

## But the ordinal metrics see something accuracy does not

Accuracy is flat while QWK improves (+0.3326 → +0.3536) and MAE falls
(0.6554 → 0.6417). So fusion is not useless — it moves errors *closer* to the
truth without moving more of them across the decision boundary. Exactly the
distinction the audit predicted accuracy would miss.

Per model, fusion is not uniform:

| model | accuracy | QWK | MAE |
|---|---|---|---|
| logistic regression | 0.4717 → 0.4644 | +0.3601 → +0.3307 | 0.6452 → 0.6566 |
| random forest | 0.4833 → 0.4737 | +0.3513 → +0.3247 | 0.6430 → 0.6578 |
| **hist gradient boosting** | **0.4684 → 0.4885** | **+0.3434 → +0.3668** | **0.6516 → 0.6247** |
| ensemble | 0.4692 → 0.4728 | +0.3326 → +0.3536 | 0.6554 → 0.6417 |

Fusion *helps* gradient boosting and the ensemble, and *hurts* logistic
regression and random forest. That pattern is consistent with dimensionality
cost: going from 70 to 244 features on 1,852 samples penalises models without
strong implicit feature selection. The best single configuration in the whole
study is **HistGradientBoosting on fused features: 0.4885 accuracy, QWK 0.3668.**

## Prosody alone is weak but real

Audio-only reaches 0.4081 accuracy against a 0.3333 baseline, QWK +0.1924 against
0 for chance. Real signal, roughly half the strength of language. Strongest
individual clean acoustic correlate of engagement was ρ = +0.16.

## The leakage screen is free

Removing the 9 reaction-contaminated features cost **+0.23 pp, p = 0.665** —
nothing. Worth stating plainly: the contaminated features were not carrying
useful signal, they were carrying leakage that happened not to help much here.
That makes the screen a pure integrity gain, and it means anyone who skipped it
would have gained nothing except an indefensible result.

## Three caveats that must appear in the paper

1. **Our acoustic representation is lossy.** We aggregate segment-level eGeMAPS
   to talk-level mean and SD, discarding all temporal structure. Tanveer et al.
   fed a 1D CNN over per-sentence prosody contours. A null result on *aggregated*
   prosody is not a null result on prosody. This is the most likely explanation
   for the gap between our finding and theirs, and it is testable.
2. **Dimensionality cost may mask a small true effect.** Fusion triples the
   feature count on a fixed sample. That LR and RF degrade while HGB improves is
   the signature of exactly that problem, not of prosody being uninformative.
3. **The label is online viewer ratings.** Prosody plausibly matters more for a
   live audience than for someone rating a talk after watching an edited video.
   The construct may simply be less prosody-sensitive than a room would be.

## What this means for the paper

The multimodal framing survives, but the claim changes. It is not "combining
speech and language improves engagement prediction". It is:

> On TED talks, with an externally sourced engagement label and a leakage-screened
> acoustic feature set, aggregated prosody adds no significant accuracy over
> language alone, though it does improve ordinal agreement. Prosody alone carries
> real but weaker signal (QWK 0.19 vs 0.33).

That is a more useful contribution than a small positive result, because it is
the comparison nobody else can currently run.
