# Self-audit — what a reviewer would attack

Every finding here comes from a check actually run against the data, not from
reasoning about what might be wrong. Ordered by severity. Three items are
corrections to claims already made in this project.

## CRITICAL

### 1. Segment-gap "pause" features leak audience reaction

TED-LIUM's segmentation strips non-speech. What sits *between* consecutive
segments is therefore substantially the removed applause and laughter — so any
pause feature computed from segment timestamps is an audience-reaction measure
wearing a prosody costume.

Measured over 444 talks with both timestamps and transcripts:

| gap feature | ρ with (Laughter) | ρ with (Applause) | ρ with label |
|---|---|---|---|
| total gap time | **+0.496** | +0.367 | +0.129 |
| count of gaps > 1 s | **+0.442** | +0.284 | +0.052 |
| mean gap | +0.385 | +0.340 | +0.202 |
| non-speech fraction | +0.388 | +0.334 | +0.206 |

This nearly entered the pipeline: pause statistics were listed as "free from the
segment timestamps, no extra download needed."

**Consequence.** Between-segment timing features are excluded from the model.
Within-segment features are unaffected — eGeMAPS is computed on speech inside a
segment, and `words_per_sec` divides a segment's word count by its own duration.
Both are clean.

**Upside.** This is a genuine finding. The same leakage channel exists in *both*
modalities: visible in text as `(Laughter)` markers, invisible in audio as
segmentation gaps. Any work using TED-LIUM segment timing for pause or fluency
features inherits it silently. That belongs in the paper.

## MAJOR — corrections to claims already made

### 2. The reaction-marker effect is not statistically significant

Reported as "+2.59 pp from transcript reaction markers". Paired t-test across the
5 CV folds:

| comparison | difference | t | p |
|---|---|---|---|
| A vs A2 (speaker leakage) | −0.14 pp | −0.10 | 0.925 |
| A vs B (reaction markers) | **+2.59 pp** | +1.96 | **0.122** |
| A vs C (circular label) | +39.42 pp | +30.01 | <0.0001 |

Five paired folds is very little power. The circular-label result is
overwhelming and safe. The marker result is **suggestive, not established**, and
must be described that way until we have more folds.

**Fix:** repeated stratified CV (5 × 10 = 50 estimates) and report confidence
intervals rather than fold SD.

### 3. "Essentially unrelated to engagement" was too strong

The circular label agrees with the real label on 733/2045 = 35.84% of talks.
Binomial test against chance (1/3): **p = 0.0088**, 95% CI lower bound 0.3409.

So it is *statistically* above chance — I described it as indistinguishable from
chance, which is wrong. The honest phrasing: **statistically distinguishable from
chance, but by 2.5 percentage points — a negligible effect.** A system reporting
88.3% accuracy on a target that carries almost no information about real audience
engagement. That is still damning, and it is defensible.

### 4. TEDx is a much weaker domain shift than claimed

TEDx was proposed as a free out-of-distribution test — "independently organised,
amateur speakers, lower production values". The data does not support that
framing. TEDx talks that appear on TED.com are **editor-curated**, so they are
the best TEDx talks, not typical ones:

| | TEDx (n=393) | other (n=1654) |
|---|---|---|
| median engagement score | 0.02 | 0.03 |
| median views | 1,112,964 | 1,174,909 |
| median duration | 850 s | 862 s |
| median word count | 2,140 | 2,066 |

Near-identical on every dimension. Still worth running as a robustness check
because it costs nothing, but it must not be presented as out-of-distribution
validation. It is a mild within-distribution split.

## MODERATE — reviewers will ask

### 5. Severe multicollinearity in the text features

Condition number of the feature correlation matrix ≈ 7×10¹⁶ — effectively
singular. Six readability measures are near-duplicates of one another:

| pair | \|r\| |
|---|---|
| Flesch-Kincaid ~ Gunning Fog | 0.987 |
| Flesch-Kincaid ~ ARI | 0.984 |
| Gunning Fog ~ SMOG | 0.975 |
| Flesch Ease ~ SMOG | 0.968 |

They are all functions of syllable and word length, so this is expected — but it
means we have roughly one readability feature, not six, and any coefficient
interpretation from a linear model is unstable. Tree ensembles are unaffected in
accuracy but their feature importances get split arbitrarily across the
duplicates.

**Fix:** collapse the readability block (keep one, or take the first principal
component) before reporting any feature-importance claim.

### 6. Tertile cutpoints are arbitrary for a sizeable minority

Binning forces a 33/33/33 balance that does not exist naturally. The underlying
score is skewed (−0.97) and leptokurtic (+1.42), and the two cutpoints sit only
0.81 SD apart. **266 talks (13.0%) fall within ±0.02 of a cutpoint** — their
class is close to a coin flip, and plain accuracy punishes the model equally for
a near-boundary miss and a Low-called-High miss.

**Fix:** report **QWK** and **MAE** as ordinal metrics, plus Spearman ρ against
the continuous score. QWK is the standard metric for exactly this situation in
automated essay scoring, and there is a differentiable formulation if we ever
want to optimise it directly.

### 7. Debiasing changes little

Spearman between raw composite and debiased residual is **0.9865**; only **8.8%**
of talks (180/2047) change tertile. A reviewer will reasonably ask whether the
debiasing step does anything at all.

The planned with/without-debiasing ablation answers this directly, and the answer
is legitimate either way — but we should not describe debiasing as important
until that ablation is run. The `+log(views)` variant moves 15.2% of talks, so
the choice of confound set matters more than the debiasing step itself.

## CHECKED AND CLEAN

- **No duplicate or near-duplicate transcripts** (0 talks share a 60-word opening).
- **Label is stationary over time** — ρ(publish year, label) = −0.032, so a
  temporal split is viable and won't confound drift with generalisation.
- **Duration-derived features do not re-inject removed variance.** Duration was
  regressed out of the label; `duration_sec` now correlates +0.013 with it, and
  `meta_n_words` (ρ=0.92 with duration) correlates −0.02. No backdoor.
- **No speaker leakage** — speaker-disjoint folds differ by −0.14 pp.

## Method upgrades worth adopting

1. **QWK as the headline metric**, with accuracy secondary. Standard for ordinal
   assessment; directly addresses finding 6.
2. **Repeated stratified CV (5×10)** with bootstrap CIs instead of 5 folds and a
   fold SD. Addresses finding 2 — the current protocol cannot detect a 2.6 pp
   effect.
3. **Regression on the continuous score** alongside classification, reported as
   Spearman ρ and R². Makes the result independent of binning, and gives direct
   comparability with Segal et al.'s R² = 0.29.
4. **Collapse correlated feature blocks** before any importance claim.
5. **Report the audio leakage channel as a contribution**, not just avoid it.
