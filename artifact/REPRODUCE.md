# Reproducing the results

Every number in the paper comes from a script in `scripts/` writing JSON to
`outputs/`. Nothing is transcribed by hand. This file maps each claim to the
command that produces it and the file that holds it.

## Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
```

`requirements.lock` pins exact versions. Results were produced on macOS 14
(arm64), Python 3.11, 12 cores. Every script fixes its seeds; the model
families, fold counts and thresholds are constants at the top of
`scripts/leakguard.py`.

Datasets are fetched from OpenML at run time rather than redistributed. The
frozen holdout suite is identified by SHA-256 over its dataset-id list, so a
re-run either reproduces the same thirty datasets or fails loudly.

## The detector

`scripts/leakguard.py` is the library. It is importable and has no project
dependencies:

```python
from leakguard import LeakGuard
print(LeakGuard(X, y).audit().report())
```

`audit()` runs only the checks needing no privileged knowledge. `run_all()`
adds the five that need a label recipe, an artifact channel, alternative label
definitions, or a named confound.

Self-test against this project's own known-leaky and known-honest conditions:

```bash
python scripts/leakguard.py --self-test
```

## Claim to command

| Claim | Command | Output |
|---|---|---|
| Three leakage channels priced (38.25pp, 2.44pp, gap timing) | `python scripts/phase3_leakage_audit.py` | `outputs/phase3/leakage_audit.json` |
| System performance, per task | `python scripts/phase6_per_category.py` | `outputs/phase6/per_category.json` |
| Label-definition sensitivity, 0.107 QWK | `python scripts/phase7_generalization.py` | `outputs/phase7/generalization.json` |
| Detector on the first 26 benchmarks (71 in total) | `python scripts/phase30_wide_audit.py` | `outputs/phase30/wide_audit.json` |
| Detector on 45 further benchmarks (71 in total) | `python scripts/phase36_wide_audit_v2.py` | `outputs/phase36/wide_audit_v2.json` |
| Baselines over the full suite | `python scripts/phase38_baselines_full.py` | `outputs/phase38/baselines_full.json` |
| Localisation and removal, 150 cases | `python scripts/phase39_localization_removal.py` | `outputs/phase39/localization_removal.json` |
| Operating envelope, nine leak mechanisms | `python scripts/phase37_operating_envelope.py` | `outputs/phase37/operating_envelope.json` |
| Two-sided rule validation (rejected on the holdout; shipped disabled) | `python scripts/phase40_detector_v2_validation.py` | `outputs/phase40/detector_v2_validation.json` |
| Regime crossover, marginal vs spread | `python scripts/phase41_regime_analysis.py` | `outputs/phase41/regime_analysis.json` |
| Partial-leakage sensitivity | `python scripts/phase42_partial_leakage.py` | `outputs/phase42/partial_leakage.json` |
| Composite against every baseline | `python scripts/phase44_composite_vs_all.py` | `outputs/phase44/composite_vs_all.json` |
| 1D CNN against aggregation | `python scripts/phase34_sequence_cnn.py` | `outputs/phase34/sequence_cnn.json` |
| Model-family robustness, 3x3x2 | `python scripts/phase45_family_robustness.py` | `outputs/phase45/family_robustness.json` |
| Frozen holdout, 30 unseen benchmarks | `python scripts/phase43_frozen_holdout.py --evaluate` | `outputs/phase43/frozen_results.json` |
| Label provenance of all 71 published labels | `python scripts/phase47_label_provenance.py` | `outputs/phase47/label_provenance.json` |
| A real leak nobody planted (ELEC2) | `python scripts/phase48_real_leak_elec2.py` | `outputs/phase48/real_leak_elec2.json` |
| Baselines, scored where the screen works | `python scripts/phase49_baseline_comparison.py` | `outputs/phase49/baseline_comparison.json` |
| Cluster-aware intervals | `python scripts/phase52_cluster_intervals.py` | `outputs/phase52/cluster_intervals.json` |
| Why ridge fails on a linear composite | `python scripts/phase53_ridge_probe.py` | `outputs/phase53/ridge_probe.json` |
| Leak families on the sealed thirty | `python scripts/phase50_family_holdout.py --workers 11` | `outputs/phase50/family_holdout.json` |

## The frozen holdout

Two commands, deliberately separate, because the point is the order:

```bash
python scripts/phase43_frozen_holdout.py --manifest   # select and commit
python scripts/phase43_frozen_holdout.py --evaluate   # only after committing
```

`--manifest` selects thirty OpenML datasets by a rule with no judgement in it
(active, 500 <= n <= 20000, 5 <= p <= 200, 2--10 classes, ascending id,
excluding every identifier used elsewhere in the project), and writes their ids
with a SHA-256 over the list and a second over `leakguard.py`.

`--evaluate` refuses to pretend: it recomputes the detector hash and prints
whether it still matches the manifest. If `leakguard.py` changed after the
manifest was written, the run says so in its output and its JSON.

It reports `detector_frozen: false`, and here is why. The manifest's
`leakguard_sha256` was captured while the working tree held the experimental
two-sided variant of the rule. That variant was evaluated on this suite,
performed worse than the shipped one-sided default, and was reverted --- which
is the outcome the holdout was built to produce. The shipped detector therefore
does not hash to the value the manifest recorded, and the flag correctly says
so. What the manifest actually pre-registers is the *suite*: `ids_sha256` is
unchanged, and the manifest's `created_utc` precedes the `generated_at_utc` of
every result file.

`--evaluate` overwrites `frozen_results.json` in place, so both runs are kept:

| File | Rule | Result |
|---|---|---|
| `frozen_results.json` | one-sided, the shipped default | the paper's number |
| `frozen_results_twosided.json` | two-sided, `nonlinear_branch=True` | 14/30 detections, 2 false alarms |

`verify_claims.py` checks the frozen-holdout counts against the paper for
exactly this reason: a variant run left in place would otherwise contradict
the manuscript with nothing to catch it.

The manifest was written before evaluation: its `created_utc` (2026-08-20
03:46 UTC) precedes the first result file (04:54 UTC). Phase 58 below repeats
the test with a manifest whose detector hash is that of the released
`scripts/leakguard.py`, and `verify_claims.py` checks both hashes.

## What the numbers should be

Small variation is expected across platforms because the model families are
not bit-reproducible across BLAS builds. Verdicts and orderings are stable;
third-decimal drift in a ratio is not a failure to reproduce.

If a run disagrees on a verdict, that is worth reporting to us: the checks are
frozen and a disagreement means either a platform effect we have not seen or a
genuine defect.


## Label provenance (phase 47)

The paper used to call the 71 published labels honest. That was an assumption:
we had not built them, so we assumed nothing was wrong with them. This phase
replaces it with a reading of each dataset's own documentation, recording the
sentence that justifies each placement.

```bash
python scripts/phase47_label_provenance.py            # uses the cached descriptions
python scripts/phase47_label_provenance.py --refresh  # re-fetch from the OpenML API
```

Expected: 49 externally recorded, 1 derived from a feature column, 2
deterministic task labels, 6 relabelled downstream, 3 synthetic, 10
undocumented; 8 redundant entries, so 63 distinct datasets. Two of the six
relabelled sets were relabelled by us (`diabetes` and `california_housing` are
`pd.qcut` tertiles of a published continuous target), which is why the audit
covers our own preprocessing and not only other people's.

`outputs/phase47/openml_descriptions.json` is the cache every quotation is taken
from, so each classification can be checked against the source text without
network access.

## A real leak nobody planted (phase 48)

Every other detection in this project is of a leak we constructed. This one is
not. ELEC2 (OpenML 151) documents its own label as the change in New South Wales
electricity price relative to a 24-hour moving average, and `nswprice` is a
feature column.

```bash
python scripts/phase48_real_leak_elec2.py
```

Expected:

- the documented rule reproduces the published label on **99.44%** of 45,265
  rows at the 24-hour window (12 h gives 85.7%, 48 h gives 90.6%), against a
  57.5% base rate — so the documentation is verified, not taken on trust;
- the **default screen passes** at ratio **-1.72**. This is a miss, and it is
  reported as one;
- the auxiliary composite screen returns **fail**, strongest component
  `nonlinear` at **+1.72** (narrow +0.49, distributed -1.80);
- the localiser names **`nswprice` first of seven**.

The miss is the one the operating envelope predicts: the leak is a threshold on
a single column, not a composite, so the flexible family keeps its advantage and
the spread moves away from the detection region instead of towards it. The
branch that catches it is the two-sided branch the frozen holdout rejected (D5),
which is why the default is unchanged and the tension is reported rather than
resolved on a sample of one.


## Leak families on the sealed thirty (phase 50)

The central objection to a screen of this kind is that every leak it
is tested on is a z-scored sum cut at tertiles, which is the shape of the
anchor it calibrates against. This re-runs the pre-registered thirty with the
leak rebuilt under six families, three of them outside the anchor panel by
construction: `narrow` uses two columns rather than five, `quadratic` sums
squared z-scores, and `interaction` multiplies pairs. `rank` is monotone but
not linear in the raw features.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/phase50_family_holdout.py --workers 11
```

Pinning the thread counts matters. Each screen call already parallelises
internally, so running eleven workers without pinning oversubscribes the
machine by an order of magnitude; an unpinned run burned nine CPU-hours without
finishing a single dataset, while a pinned one completes a dataset in about
ninety seconds.

The published label is screened once per dataset and reused across families, so
the false-alarm count is a property of the dataset rather than of the family.

## Phase 54 — the composite on the sealed thirty

Identical to phase 50 (same manifest, same six families, same thresholds) but
scored with `lg.composite_screen()` instead of `lg.calibrated_spread()`.

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/phase54_family_composite.py
```

Pin the thread counts. Without them the worker pool oversubscribes the cores
and the run makes no progress. Writes
`outputs/phase54/family_holdout_composite.json`. Takes about forty minutes on
twelve cores.

## Phase 55 — class structure as a confound

```
python scripts/phase55_class_confound.py
```

Reads stored per-entry ratios, fits no models, finishes in seconds. Writes
`outputs/phase55/class_confound.json`.

## Phase 56 — the two decision rules side by side

```
python scripts/phase56_rule_comparison.py
```

Joins `outputs/phase50/family_holdout.json` and
`outputs/phase54/family_holdout_composite.json` on dataset name, asserts the
two share a manifest hash, and writes `outputs/phase56/rule_comparison.json`.
This is the source of Table 2's two detection columns.

## Phase 57 — the other two documented feature-derived targets

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/phase57_real_targets.py
```

Screens `climate` (OpenML 1467) and `hill-valley` (OpenML 1479) the same four
ways phase 48 screens ELEC2: default rule, composite, diagnosis, localiser.
Writes `outputs/phase57/real_targets.json`. A few minutes.

## Additions after review (phases 62 to 68)

Run each with the same thread pinning as above. Times are on 12 cores.

| Claim | Command | Output |
|---|---|---|
| Localisation, 150 cases, with the released `max_k = 25` | `python scripts/phase39_localization_removal.py` | `outputs/phase39/localization_removal.json` (the earlier `max_k = 10` output is kept as `localization_removal.max_k10.json`) |
| Localiser against L1, permutation, mutual information and impurity (Table 4) | `python scripts/phase62_localiser_baselines.py` | `outputs/phase62/localiser_baselines.json` |
| Power curve (Fig. 1b, Sect. 4.5) | `python scripts/phase63_power_curve.py --workers 4` then `python scripts/phase63b_power_fine.py` | `outputs/phase63/power_curve.json`, `power_curve_fine.json` |
| Variation of R over five draws of anchors and folds (Sect. 4.8) | `python scripts/phase64_anchor_variance.py --workers 5 --draws 5` | `outputs/phase64/anchor_variance.json` |
| Deepchecks feature-label check via ppscore (Table 3) | `python scripts/phase65_pps_baseline.py` | `outputs/phase65/pps_baseline.json` |
| Balanced accuracy and log-loss on skewed labels (Sect. 4.8) | `python scripts/phase66_balanced_accuracy.py` | `outputs/phase66/balanced_accuracy.json` |
| All 71 entries under the released screen | `python scripts/phase69_rescore_suite.py --workers 10` | `outputs/phase69/suite.json` (supersedes the verdicts of phases 30 and 36, which used a single anchor) |
| Every 71-entry number: Table 2 column 1, Table 3 decidable column, Sect. 4.3 | `python scripts/phase70_suite_summary.py` | `outputs/phase70/suite_summary.json` |
| CPU time per run (Sect. 4.8) | `python scripts/phase71_runtime.py` | `outputs/phase71/runtime.json` |
| Hashed-30 columns (Table 2) | `python scripts/phase67_sensitivity_specificity.py` | `outputs/phase67/sensitivity_specificity.json` |
| Results figure (Fig. 1) | `python scripts/phase68_results_figure.py` | `paper/acm/figs/fig_results.pdf` |

Phase 65 reimplements the Deepchecks `FeatureLabelCorrelation` check from its
documentation: the predictive power score of each feature (a single-feature
decision tree, 4-fold weighted F1 against the better of the majority-class and
shuffled-label baselines, rows capped at 5,000), flagged above 0.8.

Phase 70 applies the leakage definition of Kaufman et al.: of the three
feature-derived published labels only ELEC2 (provenance class D) counts as
leaked, so the paired rate excludes it alone.

Afterwards `python artifact/verify_claims.py` should report every claim as ok.

## Phase 58 — a second hashed suite, with the released detector

```
python scripts/phase58_second_sealed_tranche.py --evaluate --workers 10
```

Selects the next 30 OpenML datasets by the phase 43 rule, excluding every id
already used. `outputs/phase58/second_manifest.json` records hashes of the
identifier list and of the released `scripts/leakguard.py`, written before any
label was built; `second_results.json` holds both rules' verdicts on the
published labels and on the six constructed recipes. The default rule fails no
published label and gives paired detections on 23 and 21 of 24 entries for the
two panel recipes. The composite fails 22 of the 30 published labels; 15 of
those are labels generated from the features by design (fourteen `fri_c*`
Friedman functions and `puma32H`). Sect. 4.4 of the paper reports these
numbers, and `verify_claims.py` checks them.
