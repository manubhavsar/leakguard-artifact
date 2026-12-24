# About this release

This repository is the public release of the code and stored outputs behind
the paper. It contains the detector (`scripts/leakguard.py`), every experiment
script, the JSON and CSV outputs behind each reported number, the two hashed
manifests, the provenance evidence for the 71 published labels, the results
figure, and the demo service.

`artifact/verify_claims.py` recomputes every number the paper reports from the
stored outputs, and `artifact/REPRODUCE.md` maps each number to the script and
output that produce it.

Not included:

- the manuscript source, which is published with the paper;
- working notes, slide material and earlier drafts;
- three institutional logo files;
- datasets, which are fetched from public registries by identifier.

Personal names, institutions and contact details in the working files are
replaced with placeholders. The working history is not carried over; the
order in which the hashed manifests and their results were written is
recorded in their own `created_utc` and `generated_at_utc` fields.

Release v1.1 adds the checks for the second hashed suite (phase 58) and the
detector hashes, the per-recipe panel of the results figure, and a script that
computes the second rater's agreement (`docs/second_rater/kappa.py`). Release
v1.0 is the first public version.
