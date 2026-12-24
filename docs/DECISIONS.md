# Design decisions

Decisions that shape the work, with the reasoning and the evidence behind them,
so they can be revisited rather than re-argued.

## D1a — REVISED: extraction runs locally, unattended

**Revised 2026-08-15, superseding D1 below.**

Two things changed after D1 was written.

First, a working HuggingFace credential was already stored on the machine from a
previous login, so no new credential and no manual setup step was needed.

Second, and decisively: D1 assumed a human would babysit the job, which made
Kaggle's speed worth its setup friction (a secret has to be added through the web
UI — the Kaggle API cannot set one). If the job runs unattended instead, wall
clock costs nobody's attention and the friction is pure loss.

The sequential design was then the real problem, not the location. Measured on
the first file: **446 s downloading, 23 s extracting**. Downloading dominates
19:1, so the script now overlaps five concurrent downloads with extraction.

| | measured |
|---|---|
| sequential, as originally written | ~13 h |
| 5-way overlapped (actual) | **0.57 shards/min → ~3 h** |
| errors across the first 17,885 segments | 0 |

Kaggle remains the documented fallback in [PHASE2_KAGGLE.md](PHASE2_KAGGLE.md)
and the script still runs there unmodified — it detects `/kaggle/working` and
reads Kaggle Secrets when present.

The original reasoning is kept below because the local-vs-cloud measurements in
it are still the evidence for why bandwidth, not compute, is the binding
constraint.

## D1 — Acoustic feature extraction runs on Kaggle Notebooks (superseded by D1a)

**Decided 2026-08-15.**

Local extraction is bandwidth-bound, not compute-bound. Measured against the
TED-LIUM mirror from this machine:

| | throughput | time for 52.7 GB |
|---|---|---|
| single connection | 1.24 MB/s | ~11.8 h |
| 8 parallel connections | 2.12 MB/s | ~6.9 h |

Parallelism gains almost nothing, so the limit is the local uplink (~17 Mbps),
not server throttling. Feature extraction itself is roughly half an hour across
12 cores. Running locally would mean ~7 h of downloading, repeated in full for
any change to the feature set.

Kaggle over Colab:

| | Kaggle | Colab (free) |
|---|---|---|
| session runtime | 12 h | ≤12 h, **disconnects after ~90 min idle** |
| CPU RAM | 30 GB | ~12–13 GB |
| disk | 20 GB + 5 GB | ~80 GB |
| limits | predictable | inconsistent, no guarantees |

The idle disconnect decides it: this is an unattended batch job, and Colab drops
sessions when the tab is not focused. Kaggle's smaller disk does not bind
because the job streams (see D2). No GPU is required — openSMILE and librosa are
CPU-only.

## D2 — Audio is streamed and discarded, never stored in bulk

Parquet files are processed one at a time: read a file, extract per-segment
features, discard the audio, append to a feature table. Peak disk stays around
1 GB against a 52.7 GB corpus.

The pass extracts a **superset** of acoustic features in one go, because a second
pass costs another full download. Per-segment features are kept rather than
talk-level aggregates, so any aggregation can be recomputed offline:

- 270,323 segments × 88 eGeMAPSv02 functionals ≈ 95 MB

Only that feature matrix comes back from Kaggle. Talk-level aggregation, joins
and modelling all happen locally against the canonical dataset.

## D3 — Credentials never transit chat

The HF token pasted in conversation on 2026-08-15 was rotated. Its replacement
goes into **Kaggle Secrets** and is read inside the notebook via
`UserSecretsClient`. It is not needed locally, is not shared, and does not appear
in this repo.

## D4 — Paper framing

The degree project is, and stays, a speech-and-linguistic system for predicting
audience engagement. That system is the spine. The methodological results are
what make it publishable rather than a re-run of Tanveer et al. (2019), who
already reported AUC 0.83 on this data with text + prosody.

Ordered as they should appear in the paper:

1. **The system and a clean modality ablation.** Text vs prosody vs both, on the
   same 1,854 talks under one label definition. Prior work cannot isolate this —
   Tanveer's audio pipeline is no longer reproducible (their data drop is gone,
   `LIUM/tedlium` was removed from the Hub, and their forced-alignment step is
   unverifiable). This is the stated project, and it answers a question the
   literature has left open.

2. **Circularity audit.** Reproduce a v1-style circular label — one computed from
   a formula over the same features the model consumes — on this exact data, and
   quantify how much accuracy it inflates against the honest external label. A
   concrete number for an error that recurs in this literature, using our own
   prior failure as the case study.

3. **Label-definition sensitivity.** Report how far results move across the label
   variants already built in phase 1 (share-of-ratings vs per-million-views,
   Informative in or out, views residualised or not). Establishes how much a
   reported score depends on label construction choices that papers usually
   state in a single sentence.

4. **Released benchmark.** The verified 1,854-talk multimodal set plus the join
   audit, as a reproducible artifact.

**Not** contributions, and not to be pitched as such: three-class instead of
14 binary (a reframing), k-fold instead of a single split (correct practice, not
a result), classical ensemble instead of neural nets (likely to score lower), and
an LLM coaching layer (a crowded space per Liang et al. 2026, and hard to
evaluate).

**Venue expectation:** a workshop (WASSA, BEA, SLaTE) or LREC's resource track is
realistic. ACL/EMNLP main track is not. The paper's claim is methodological, so
it does not need to beat AUC 0.83 — but it must not be presented as if it tried
and succeeded.

---

## D5 — The calibrated ratio is read in one direction only

**Decision.** `calibrated_spread` fails a label when `R >= 0.75`. The
symmetric reading — flagging `|R| > 1` in either direction — exists in the code
as `nonlinear_branch=True` and ships **disabled**.

**Why the extension was attractive.** A circular label built by a linear
composite drives `R` positive; one built by a nonlinear rule drives it sharply
negative, because the flexible families recover what no hyperplane can
(quadratic −3.73, interaction −2.86, sign parity −2.08). Sign parity has no
marginal correlation with any column, so no association-based screen sees it at
all. On the synthetic sweep — six constructed families at three seeds each —
reading both directions raised detection from 5 of 18 runs to 14 of 18, with
the honest controls unchanged.

**Why it was reverted.** The held-out suite of thirty datasets, selected and
hashed before either rule was evaluated on it, disagreed. Two-sided: 14
detections of 30 and two false `fail` verdicts. One-sided: 17 of 30 and none.
The reason is that a detection is a *conjunction* — the circular label must
fail **and** the honest one must pass — so a rule that fires more often on
honest data destroys detections rather than adding them. Real tabular labels
carry genuine nonlinear structure that flexible models exploit.

**What this decision is really about.** A sealed test rejecting a later change,
and the pre-registered default standing, is the use the holdout was built for.
The branch remains available to a practitioner with specific reason to suspect
nonlinear construction.

**Consequence for the artifact.** `--evaluate` overwrites
`outputs/phase43/frozen_results.json` in place, and the two-sided run did
exactly that, leaving a committed file that contradicted the paper. Both runs
are now kept (`frozen_results_twosided.json`), and `artifact/verify_claims.py`
checks the frozen-holdout counts so the same drift cannot recur silently.

## D6 — Privacy-leakage definitions are excluded from the baseline suite

**Decision.** The 71-benchmark comparison in `phase38` deliberately omits
differential privacy, k-anonymity and membership-inference baselines.

**Why.** They address whether an individual record can be re-identified. This
project addresses whether a *label* can be reconstructed from its own features.
Scoring them against target leakage would be a category error dressed up as a
comparison — they are not weak baselines here, they answer a different
question.

## D7 — "Honest" was an assumption; it is now an audited claim (2026-11-03)

The paper described the 71 published labels as honest. That rested only on the
fact that we did not build them, which is a fact about us. A
reviewer said so plainly, and they were right.

`scripts/phase47_label_provenance.py` reads the distributed documentation of all
71 and records, with a quotation, which class each label falls in. Outcome:
49 externally recorded, 1 derived from a feature column, 2 deterministic task
labels, 6 relabelled downstream, 3 synthetic, 10 undocumented.

Two findings cut against the paper:

- **Two of the six relabelled sets were relabelled by us.** `diabetes` and
  `california_housing` are published continuous targets that
  `phase19_leakguard_external.py` cuts into tertiles with `pd.qcut`. Our own
  preprocessing was part of the provenance we claimed to be clean of.
- **The 71 are not 71 independent tests.** Eight entries duplicate data already
  in the suite. `breast_cancer` and `wdbc` are the same 569x30 matrix, verified
  identical to 3e-07. The five `mfeat` sets are five feature extractions of one
  collection of 2,000 numerals sharing a single label vector. `wall-robot` and
  `robot-nav` are wide and narrow sensor views of one set of recordings. 63
  distinct datasets remain.

The false-alarm claim is now stated against the 49, which is a narrower claim on
a smaller sample than the one the submitted paper made. Keeping the larger
number would have been indefensible once the audit existed.

## D8 — A real leak was found, and the default screen misses it (2026-11-03)

The standing objection to every detection result in this project was that we
planted the leaks. Phase 47 turned up one we did not: ELEC2 (OpenML 151), the
Electricity benchmark. Its own description says the class "identifies the change
of the price (UP or DOWN) in New South Wales relative to a moving average of the
last 24 hours", and `nswprice` is feature column three.

`scripts/phase48_real_leak_elec2.py` verifies rather than trusts this:
thresholding `nswprice` against its own trailing 24-hour mean — no fitted
parameter — reproduces the published label on 99.44% of 45,265 rows against a
57.5% base rate. The documentation is correct.

Run on that label the default screen **passes**, at ratio -1.72. It is a miss.
It is also the miss the operating envelope predicts: the leak is a threshold on
one column, so the flexible family keeps its advantage and the spread moves away
from the detection region. The auxiliary composite screen returns `fail` with
the sign-flipped component at +1.72, and the localiser names `nswprice` first of
seven.

**The default was not changed.** The branch that catches ELEC2 is the two-sided
branch that D5 disabled after the frozen holdout rejected it (14 detections and
2 false alarms, against 17 and 0). One real case is not grounds to overturn a
sealed result, and reporting the tension is better than resolving it on a sample
of one. What did change: the paper now states the scope as approximately linear
composites, and recommends localising even on a `pass`.

Independent critique of this benchmark on other grounds: Zliobaite,
arXiv:1301.3524, 2013.

## D9 — The 71-suite headline was over-counted (2026-11-05)

Two AI reviews of the revised paper both flagged that Table 2 reported `n=21`
while Table 1 reported 38 decidable. Chasing that found a worse defect.

**Table 1 mixed two detectors.** For the 26 datasets of phase 30 it reported
`full_audit` (13 detections, all eight checks); for the 45 of phase 36 it
reported the calibrated ratio alone (18). The row was labelled "calibrated
ratio" throughout.

**`covtype` was counted as decidable.** Its `inconclusive` flag is false, but
its verdict is `skipped`: no anchor could be built on it, so it never received
a verdict at all. phase 30's own summary counts it, and the paper inherited
that.

Recounted with the calibrated ratio across both files:

| | fixed 10 | added 16 | added 45 | all 71 |
|---|---|---|---|---|
| fixed threshold | 1 | 2 | 6 | 9 |
| calibrated ratio | 6 | 6 | 18 | **30** |
| inconclusive | 2 | 7 | 24 | 33 |
| skipped | 1 | 0 | 0 | 1 |
| decidable | 7 | 9 | 21 | **37** |
| detected when decidable | 6/7 | 6/9 | 18/21 | **30/37** |

The headline is 30 of 37, 81%, Wilson [66%, 91%], not 31 of 38 at 82%
[67%, 91%]. `verify_claims.py` now recounts both audit files itself so this
cannot drift again.

The false-fail interval was also quoted on the wrong denominator. 0/71 gives an
upper bound of 5.1%, but 34 of those entries were declined or skipped and could
not have produced a fail. On the 37 that received a verdict the bound is 9.4%.

## D10 — The redundancy is now priced, not just confessed (2026-11-05)

The paper admitted that eight entries duplicate data without adjusting any
interval, which both reviews called out as worse than not admitting it.
`phase52_cluster_intervals.py` assigns entries to one cluster per underlying
collection and resamples collections rather than entries.

Among the 37 decidable entries the redundancy is mild: 33 distinct collections,
with only `breast_cancer`/`wdbc` and four `mfeat` views sharing data. The
cluster bootstrap gives [68%, 92%] against [66%, 91%] by entry. The redundancy
does not materially inflate this result, which could only be established by
checking.

## D11 — The ridge anomaly is mechanical (2026-11-05)

`phase53_ridge_probe.py` tests the obvious hypothesis and it holds.
`RidgeClassifier` fits one-versus-rest on ±1 targets, and the middle tertile of
a composite lies between the outer two on the same axis, so no hyperplane
separates it from their union. On a three-class composite ridge recovers the
outer classes at recall 0.987 and the middle at 0.257. Cut the same composite
into two classes and ridge reaches 0.958 against 0.976 for logistic regression.

The failure belongs to the one-versus-rest reduction on an ordinal cut, not to
ridge regularisation. The precondition the paper states is therefore checkable
rather than folkloric: the linear representative must recover a linear
composite on the anchor before a verdict is issued.

## D12 — The composite is the sensitivity answer, and it costs specificity

Phase 50 showed the default one-sided rule is blind to three of six leak
families on the sealed thirty. Phase 54 re-scored the identical suite with the
composite statistic and phase 56 joined the two. The composite recovers 38
leaks in the three families the default cannot see at all (16/30 quadratic,
16/30 interaction, 6/29 two-column) and raises rank-transform detection from
2/21 to 9/30, while firing on the published label of 8 of the 30 datasets
against 0 for the default.

Decision: ship the default as the gate and the composite as a second reading
taken after a `pass`. Report both columns in the paper rather than picking the
flattering one. This is the quantitative justification for the three-statistic
design that the paper previously asserted from a single earlier run.

## D13 — Three documented real targets, not one

Phase 47 classified three of the 71 labels as functions of their own feature
columns: `electricity` (D), `climate` (T), `hill-valley` (T). Phase 48 screened
the first; phase 57 screens the other two. Results:

* `electricity` — default `pass` (-1.72), composite `fail` via the
  sign-flipped component (+1.72), localiser names `nswprice` first of seven.
* `climate` — both rules `pass`. Base rate 0.915, linear 0.911, flexible
  0.913: no model separates the classes, so there is no gap to read.
* `hill-valley` — raw family spread `fail` (linear 0.961 vs flexible 0.573,
  the largest gap in the project) but the calibrated screen returns
  `inconclusive` because the anchor spread is -0.106. The reference composite
  is recovered better by the flexible families than by the linear
  representative, so the ratio has no denominator.

Decision: report all three with their mechanisms. The miss on `climate` is
benign (nothing is learnable) and the abstention on `hill-valley` is the
designed behaviour of the tau guard, which also demonstrates the stated
precondition failing in the wild. Reporting one case looked stronger and was
weaker.

## D14 — Class structure is not what produces the passes

Phase 55: across the decidable entries (2 to 26 classes) the ratio on published
labels has no association with class count (Spearman rho -0.117, p 0.613), the
anchor spread is flat in class count (rho +0.015, p 0.949), and binary versus
multiclass is indistinguishable (Mann-Whitney p 0.915). The largest published
label ratio anywhere is +0.583 against a +0.75 threshold. The zero-false-fail
result is a margin, not a set of near misses propped up by the anchor's
three-class shape.

## D15 — Cutting the paper to fifteen pages including references

Five prose-compression passes moved the page count by roughly a third of a
page; floats and structure moved it by three. What was removed: the study
roadmap table (replaced by a prose paragraph), the nine-family envelope figure
(the sealed six-family table supersedes it), and two subsections whose findings
moved into Limitations intact (the two-sided rule's rejection on the sealed
suite, the ridge one-versus-rest precondition, and the identifiability limit).
The frozen-holdout and six-family subsections were merged because they run on
the same thirty datasets. No finding was dropped; the reference list was
abbreviated rather than shortened.

## D16 — The second sealed tranche landed on synthetic data, and that is the finding

Phase 58 selected the next thirty OpenML ids by the phase 43 rule, hashed and
committed before any label was built (commit 99251d1), then scored both rules
over the six families.

Headline numbers, which are misleading without the names:

| family | default | composite |
|---|---|---|
| equal | 23/24 | 2/29 |
| weighted | 21/24 | 2/29 |
| narrow | 1/24 | 0/29 |
| quadratic | 0/24 | 2/29 |
| interaction | 0/24 | 2/29 |
| rank | 12/24 | 1/29 |
| `fail` on published label | 0/30 | 22/30 |

Fifteen of the thirty are `fri_c*` Friedman synthetic benchmarks, whose labels
are analytic functions of the features by construction. `puma32H`, `kin8nm` and
`bank8FM` are simulator outputs. The composite's 22 `fail` verdicts are
therefore mostly *correct detections* on genuinely feature-derived targets, and
the default's clean 0/30 means it missed all fifteen.

Two conclusions, and the second was nearly a published error:

1. The default rule replicates on a fresh hash-committed suite and improves:
   23/24 on equal weights against 17/21 on the first tranche, and rank
   transforms rise from 2/21 to 12/24, with no `fail` on any published label.
2. Calling those 22 "false alarms" would have been wrong. A mechanical
   selection rule has no content control, so it can land on a tranche where a
   `fail` is the right answer. This is the same discipline the paper argues for
   and it very nearly caught us out.

Decision: nothing from phase 58 goes into the submission. It needs a
provenance audit of the thirty first, then both rules re-scored split by
synthetic versus externally recorded. Reported as-is it would be an
overreach, and every composite claim in the paper is already scoped to the
suite it was measured on, so the submission is not wrong without it.

The follow-up value is high: fifteen non-planted feature-derived targets is five times the real-world evidence the paper currently has, and the default
rule's miss on all fifteen is a sharper statement of its envelope than any
planted family.

**Update (revision).** Reported in Sect. 4.4 with the provenance split taken
from the OpenML names: of the composite's 22 `fail` verdicts, 15 are labels
generated from the features by design (fourteen `fri_c*` and `puma32H`). The
suite's manifest carries the released detector's hash, so it is also the
held-out test of the released code that the first tranche cannot be.

---

## 2026-12-20 — revision after review

Decisions taken in response to the reviews:

1. **Definition of leakage.** Adopted Kaufman et al.: feature-derived is a
   property of the label; leaked is a judgement about whether the construction
   makes the task trivial or different from what is claimed. This resolves the
   Climate contradiction reviewer 3 found. Only ELEC2 (class D) counts as leaked;
   Climate and Hill-Valley (class T) are legitimate, and a pass on them is
   correct. The headline moves from 29/35 to 30/36.
2. **The localiser rerun.** The stored phase-39 output predated the `max_k`
   change. We report the numbers the released code gives, including the two
   wrong-column cases, and drop "never selects a wrong column". The R2R says why
   the numbers moved; the paper body does not carry revision history.
3. **Settings overstated.** The paper said group-disjoint folds and repeated
   seeds. Corrected to what ran, and measured the consequence with five independent
   draws (phase 64).
4. **Deepchecks.** Implemented its FeatureLabelCorrelation check through
   ppscore with the documented default cut of 0.8, not installed Deepchecks
   itself, to keep the dependency set small. Method stated in phase 65.
5. **L1 result reported as found.** L1 ranks as well as our localiser. We say so
   and locate the contribution in the cut, which is where the data put it.
6. **Balanced accuracy.** Kept accuracy as the default: balanced accuracy removes
   one borderline warn but fails an externally recorded label (ozone).
7. **Page budget.** Main text plus references to 13 pages, appendices A
   (case study) and B (nine generated families) after the references, total 15.
8. **Second rater.** Not available before the deadline. Prepared a blind sheet
   (`docs/second_rater/`) and say plainly in the paper that one author rated.

9. **Suite rescored.** Checking the revision, we found the five-draw run did not
   reproduce stored ratios at the same seeds. 55 of the 71 entries predated the
   three-anchor median. All 71 were rescored (phase 69) and the weaker numbers
   reported: 33 of 40 in place of 33 of 37, 30 of 39 in place of 30 of 36. This
   replaces the figures in items 1 and 6 above.
