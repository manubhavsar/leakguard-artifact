# Anonymisation record

This repository is a sanitised mirror of the authors' working repository,
prepared for double-blind review. It contains the complete project: the
detector, every experiment script, the evidence behind every number, the
manuscript source, and the demo service.

Removed (images cannot be text-redacted):

- three institutional logo files
- one Word lock-file artifact

Replaced throughout:

- institution, school and department names -> "Anonymous Institution"
- author and team member names -> "Anonymous Author(s)"
- student identifiers -> "----"
- author email and source repository URL -> anonymous placeholders
- an internal milestone name and a brand-colour variable name
- references to the venue of a prior submission, in two script docstrings,
  `artifact/REPRODUCE.md` and `docs/DECISIONS.md`, replaced with neutral
  wording that leaves the technical content unchanged

Withheld from this mirror:

- the manuscript source `paper/acm/main.tex`, which carries the author block
- `docs/REVIEW_TRACKER.md`, an internal record of correspondence

No git history is carried over; this repository has a single commit by
"Anonymous Author". Nothing else was altered -- every script, output and
number is exactly as it appears in the working repository.
