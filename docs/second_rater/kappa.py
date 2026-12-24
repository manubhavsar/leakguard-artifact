#!/usr/bin/env python3
"""Agreement between the second rater and the first provenance rating.

Reads YOUR_CLASS from docs/second_rater/rating_sheet.csv and the first
rater's classes from outputs/phase47/label_provenance.json, then prints
Cohen's kappa over the rows the second rater filled in and lists every
disagreement with both reasons.

Run:  python docs/second_rater/kappa.py
"""
from __future__ import annotations

import csv
import json
import pathlib
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHEET = ROOT / "docs" / "second_rater" / "rating_sheet.csv"
FIRST = ROOT / "outputs" / "phase47" / "label_provenance.json"
CLASSES = "EDTRSU"


def kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[c] * cb[c] for c in set(a) | set(b)) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def main() -> int:
    first = {r["dataset"]: r for r in json.loads(FIRST.read_text())["rows"]}
    with SHEET.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    class_col = next(k for k in rows[0] if k.startswith("YOUR_CLASS"))
    reason_col = next(k for k in rows[0] if k.startswith("YOUR_REASON"))

    pairs, bad = [], []
    for r in rows:
        mine = r[class_col].strip().upper()[:1]
        if not mine:
            continue
        if mine not in CLASSES:
            bad.append((r["dataset"], r[class_col]))
            continue
        pairs.append((r["dataset"], first[r["dataset"]]["provenance_class"], mine,
                      r[reason_col].strip()))

    if bad:
        print("Rows with a class outside E/D/T/R/S/U (fix and rerun):")
        for name, value in bad:
            print(f"  {name}: {value!r}")
    if not pairs:
        print("No rows rated yet.")
        return 1

    a = [p[1] for p in pairs]
    b = [p[2] for p in pairs]
    agree = sum(x == y for x, y in zip(a, b))
    print(f"Rated {len(pairs)} of {len(rows)} labels; agreement {agree}/{len(pairs)}; "
          f"Cohen's kappa {kappa(a, b):.3f}")

    diffs = [p for p in pairs if p[1] != p[2]]
    if diffs:
        print("\nDisagreements (first rater -> second rater):")
        for name, one, two, reason in diffs:
            print(f"\n  {name}: {one} -> {two}")
            print(f"    first:  {first[name]['evidence']}")
            print(f"    second: {reason or '(no reason given)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
