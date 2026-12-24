#!/usr/bin/env python3
"""Phase 61: the detection rate with the feature-derived labels taken out.

A reviewer raised a precise objection to the 30-of-37 headline. A pair counts
as a detection when the constructed label fails and the published one passes,
but the provenance audit found three published labels in the suite that are
themselves computed from their own feature columns. For those, a `pass` is the
wrong answer, so counting one as a success credits the screen for clearing a
leaked label.

Two of the three are decidable. `climate` passes its published label and fails
its constructed one, so it currently counts as a detection. `electricity`
passes its published label and only reaches `warn` on the constructed one, so
it is already a miss. Removing both gives the rate on labels we have no reason
to believe are leaked.

Run:  python scripts/phase61_clean_detection_rate.py
Writes outputs/phase61/clean_detection_rate.json
"""
from __future__ import annotations

import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase61"


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    prov = json.loads((ROOT / "outputs/phase47/label_provenance.json").read_text())
    derived = sorted(r["dataset"] for r in prov["rows"]
                     if r["provenance_class"] in ("D", "T"))

    a = json.loads((ROOT / "outputs/phase30/wide_audit.json").read_text())["rows"]
    b = json.loads((ROOT / "outputs/phase36/wide_audit_v2.json").read_text())["rows"]
    dec = []
    for r in a:
        if r["spread_honest"] != "skipped" and not r["inconclusive"]:
            dec.append({"dataset": r["dataset"], "constructed": r["spread_circ"],
                        "published": r["spread_honest"],
                        "detects": bool(r["spread_detects"])})
    for r in b:
        if not r["inconclusive"]:
            dec.append({"dataset": r["dataset"], "constructed": r["cal_circ"],
                        "published": r["cal_honest"],
                        "detects": bool(r["cal_detects"])})

    excluded = [d for d in dec if d["dataset"] in derived]
    kept = [d for d in dec if d["dataset"] not in derived]
    hd, nd = sum(d["detects"] for d in dec), len(dec)
    hk, nk = sum(d["detects"] for d in kept), len(kept)

    report = {
        "feature_derived_in_suite": derived,
        "feature_derived_and_decidable": excluded,
        "headline": {"detected": hd, "decidable": nd,
                     "rate": round(hd / nd, 4), "wilson": wilson(hd, nd)},
        "excluding_feature_derived": {
            "detected": hk, "decidable": nk,
            "rate": round(hk / nk, 4), "wilson": wilson(hk, nk)},
        "note": "A pass on a feature-derived published label is the wrong "
                "answer, so the headline rate credits the screen for one such "
                "pass (climate). The second decidable case (electricity) was "
                "already a miss. The excluding figure is the rate on labels "
                "we have no reason to believe are leaked.",
    }
    (OUT / "clean_detection_rate.json").write_text(json.dumps(report, indent=2))
    print(f"feature-derived in suite : {derived}")
    for d in excluded:
        print(f"  {d['dataset']:<14} constructed={d['constructed']:<6} "
              f"published={d['published']:<6} counted={d['detects']}")
    print(f"\nheadline                 : {hd}/{nd} = {hd/nd:.3f} "
          f"{wilson(hd, nd)}")
    print(f"excluding feature-derived: {hk}/{nk} = {hk/nk:.3f} "
          f"{wilson(hk, nk)}")
    print(f"\nwrote {(OUT / 'clean_detection_rate.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
