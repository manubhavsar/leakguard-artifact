# Detecting and Localising Label Leakage in Benchmark Datasets

This repository holds two things that grew out of one another:

1. **LeakGuard** (`scripts/leakguard.py`) — a portable screen that decides
   whether a dataset's label can be reconstructed from its own features, says
   *which* features are responsible, and removes them. It runs on a benchmark
   you did not build, needs no privileged knowledge of how the label was made,
   and refuses to answer when the evidence will not support one.
2. **The engagement study that motivated it** — a speech-and-language model of
   audience engagement on 2,047 TED talks, whose first version was withdrawn
   for label leakage. Rebuilding it honestly is what produced the price tags
   the screen is calibrated against.

The figure data behind the paper is in `paper/acm/figs/`; the manuscript itself is not part of this repository.

## The screen

The core statistic is the **model-family spread**: fit a family of linear
models and a family of flexible ones, and take the difference of their best
accuracies.

```
S(X, y) = max_{m in Linear} A(m, X, y)  -  max_{m in Flexible} A(m, X, y)
```

A label computed from the columns of `X` is recovered almost exactly by a
linear model, so `S` goes sharply positive. The raw value is not comparable
across datasets, so it is calibrated against a panel of three known-circular
anchor labels built on the same `X` (equal-weight, randomly weighted, noisy):

```
R(X, y) = S(X, y) / median_{a in Panel} S(X, a)
```

`R > 0.75` is **fail**, `R > 0.5` is **warn**. If the anchor panel itself
separates by less than `MIN_ANCHOR_SPREAD = 0.02`, the dataset cannot support
the comparison and the screen returns **inconclusive** rather than guessing.

```python
from leakguard import LeakGuard
print(LeakGuard(X, y).audit().report())
```

`audit()` runs the checks needing nothing but `X` and `y`. `run_all()` adds
the five that need a label recipe, an artifact channel, alternative label
definitions, or a named confound.

## What it has been tested against

| Evidence | Result | Output |
|---|---|---|
| 71 public benchmarks, both labels | verdict on **40 of 71**; **33 of 40** constructed leaks flagged; **no** published label failed | `outputs/phase70/` |
| Externally recorded labels | 27 decidable, **0** fail (Wilson 95% upper limit 12.5%) | `outputs/phase70/` |
| Separation AUC, constructed vs published | calibrated ratio **0.959** on the 40 decidable entries; best existing check 0.827 | `outputs/phase70/` |
| 30 datasets hashed before any label was built | default rule: verdict on 21, 18 of 21 detected, 0 published fails; composite catches every quadratic and interaction leak | `outputs/phase43/`, `outputs/phase67/` |
| A second 30, hashed with the released detector before any label was built | default rule: **0** published fails; paired detections on 23 and 21 of 24 for the panel recipes | `outputs/phase58/` |
| Localisation and removal, 150 controlled cases | precision **0.999**, recall **0.952**, exact set in 126; leak removed and signal kept in **142/150** | `outputs/phase39/` |
| Localiser against L1, permutation, impurity, mutual information | equal ranking to L1, precision 0.999 against 0.635 | `outputs/phase62/` |
| Power, Gaussian features | every run fails while the composite explains 99% of the label | `outputs/phase63/` |
| Five draws of anchors and folds; runtime | median-of-five fails no published label; median 16 s CPU per run | `outputs/phase64/`, `outputs/phase71/` |

`artifact/REPRODUCE.md` maps each number in the paper to the script and output
that produce it, and `artifact/verify_claims.py` checks them all.

## The engagement study

**2,047 talks** filtered to single-speaker, non-performance, transcript ≥ 450
words, ≥ 100 viewer ratings; **1,852** with verified matched audio. Label:
real TED viewer rating counts, external to every model input.

Honest three-class performance is **0.4340 QWK** with speaker-disjoint folds,
and **AUC 0.798** binary / **0.797** mean per-category. Three contamination
channels were priced under a design holding everything but the leak fixed:

| Channel | Worth | Visible under accuracy? |
|---|---|---|
| Circular label (v1, computed from the model's own features) | **+38.25 pp** | yes — it looks like a great result |
| `(Laughter)` / `(Applause)` transcript markers | **+2.44 pp** | yes |
| Segment-boundary gap timing | +0.0202 QWK raw (*q* = 0.087, n.s.) | **no** |

The circular v1 label agrees with real audience engagement on 35.84% of talks
against a 33.3% chance rate — it was worth 38 points while carrying almost no
information about the construct it claimed to measure.

Label construction is itself a large experimental degree of freedom: four
defensible definitions span **0.107 QWK**, more than most effects this
literature reports.

## Method constraints this repo is built to satisfy

1. The engagement label is external to the model's inputs — real TED viewer
   rating counts, never a formula over our own features.
2. No synthetic, mock or placeholder data in the reported pipeline. Scripts
   fail loudly instead of substituting anything.
3. Text and audio features describe the same talks under one label definition.
4. Reported metrics come from stratified k-fold cross-validation with
   mean ± std, never a single split.
5. Every number in the paper traces to a script here and a file in `outputs/`.

## Setup

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
```

Scripts that touch HuggingFace need `HF_TOKEN` in the environment. It is never
written to a file in this repo.

## Verifying the paper's numbers

```bash
./.venv/bin/python artifact/verify_claims.py
```

This recomputes each headline claim from the stored pipeline outputs and
prints paper-vs-pipeline side by side. `artifact/REPRODUCE.md` maps every
claim to the command that produces it and the file that holds the result.

Self-test the detector against this project's own known-leaky and known-honest
conditions (this needs the TED corpus, which its terms do not let us
redistribute; `docs/DATA.md` says how to obtain it):

```bash
./.venv/bin/python scripts/leakguard.py --self-test
```

## The frozen holdout

Thirty OpenML datasets selected by a rule with no judgement in it (active,
500 ≤ n ≤ 20000, 5 ≤ p ≤ 200, 2–10 classes, ascending id, excluding every
identifier used elsewhere in the project). The manifest — dataset ids, a
SHA-256 over that list, and a second over `leakguard.py` — was committed
before any result file existed.

```bash
./.venv/bin/python scripts/phase43_frozen_holdout.py --manifest   # select, then commit
./.venv/bin/python scripts/phase43_frozen_holdout.py --evaluate   # only after committing
```

`--evaluate` recomputes the detector hash and records whether it still matches
the manifest, in its output and in its JSON. `outputs/phase43/` holds the
shipped one-sided default; `frozen_results_twosided.json` holds the two-sided
variant, which the holdout rejected and which is therefore shipped disabled.

## Repository layout

```
scripts/          numbered phase scripts + leakguard.py
outputs/          JSON and CSV behind every number, committed as the evidence trail
artifact/         REPRODUCE.md, verify_claims.py, run_screen.py, requirements.lock
paper/acm/figs/   the results figure and the script inputs behind it
docs/             per-phase writeups, data provenance, decisions, self-audit
backend/          demo service
```

## Status

| Phase | State |
|---|---|
| 0 — data source audit and label characterisation | done, `outputs/phase0/` |
| 1 — dataset and labels | done, [docs/PHASE1.md](docs/PHASE1.md) |
| 2 — acoustic features | done: 270,322 segments, 458.6 h, 0 failures |
| 3 — text pipeline and leakage audit | done, [docs/PHASE3.md](docs/PHASE3.md) |
| 4 — LLM clarity scoring | done |
| 5 — modality ablation | done, [docs/PHASE5.md](docs/PHASE5.md) |
| 19, 30, 36 — detector on external benchmarks (71 total) | done |
| 37–45 — envelope, baselines, localisation, frozen holdout, robustness | done |
| 62–71 — baselines, power, stability, metrics, full rescoring of the suite | done |
| self-audit | [docs/AUDIT.md](docs/AUDIT.md) |

## Prior version

The first version of this project was withdrawn: its engagement label was
computed from a formula over the same features fed to the model, and its text
and audio halves were trained on two unrelated corpora under two unrelated
label schemes. No code, data or model is carried over. That failure is the
subject of the paper rather than an embarrassment hidden in the history.
