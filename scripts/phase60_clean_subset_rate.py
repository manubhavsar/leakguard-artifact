#!/usr/bin/env python3
"""Phase 60: the fail rate on the labels whose provenance we can actually evidence.

A reviewer made a precise objection to the headline. The paper reports zero
`fail` verdicts on 71 published labels and quotes a Wilson bound on the 37 that
received a verdict. Neither denominator is the one the claim needs. The 71
include labels of unknown provenance and three that are feature-derived, so a
`fail` on some of them would be correct rather than false. The quantity a
reader wants is the fail rate on the subset the provenance audit can evidence
as externally recorded AND that the screen actually ruled on.

This joins the phase 47 provenance classes to the phase 30 and 36 verdicts and
reports all three denominators side by side.

Run:  python scripts/phase60_clean_subset_rate.py
Writes outputs/phase60/clean_subset_rate.json
"""
from __future__ import annotations

import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase60"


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
    cls = {r["dataset"]: r["provenance_class"] for r in prov["rows"]}

    a = json.loads((ROOT / "outputs/phase30/wide_audit.json").read_text())["rows"]
    b = json.loads((ROOT / "outputs/phase36/wide_audit_v2.json").read_text())["rows"]

    # one record per entry: its published-label verdict under the shipped rule
    entries = {}
    for r in a:
        entries[r["dataset"]] = {"verdict": r["spread_honest"],
                                 "inconclusive": r["inconclusive"]}
    for r in b:
        entries[r["dataset"]] = {"verdict": r["cal_honest"],
                                 "inconclusive": r["inconclusive"]}

    def tally(names):
        v = [entries[n] for n in names if n in entries]
        ruled = [x for x in v
                 if x["verdict"] not in ("skipped",) and not x["inconclusive"]]
        return {
            "entries": len(v),
            "received_a_verdict": len(ruled),
            "fail": sum(1 for x in ruled if x["verdict"] == "fail"),
            "warn": sum(1 for x in ruled if x["verdict"] == "warn"),
            "pass": sum(1 for x in ruled if x["verdict"] == "pass"),
        }

    all71 = tally(list(entries))
    ext = [n for n, c in cls.items() if c == "E"]
    clean = tally(ext)
    derived = [n for n, c in cls.items() if c in ("D", "T")]
    der = tally(derived)

    report = {
        "q1_all_published_labels": {
            **all71,
            "note": "every entry, including those the screen declined and "
                    "those whose provenance is undocumented",
            "fail_rate_wilson_on_entries": wilson(all71["fail"], all71["entries"]),
        },
        "q2_received_a_verdict": {
            "n": all71["received_a_verdict"], "fail": all71["fail"],
            "wilson_upper": wilson(all71["fail"], all71["received_a_verdict"])[1],
            "note": "the denominator that can produce a fail at all",
        },
        "q3_documented_clean_and_ruled_on": {
            "externally_recorded_total": len(ext),
            "of_those_received_a_verdict": clean["received_a_verdict"],
            "fail": clean["fail"], "warn": clean["warn"], "pass": clean["pass"],
            "wilson_upper": wilson(clean["fail"],
                                   clean["received_a_verdict"])[1],
            "note": "the subset whose independence from the features the "
                    "documentation evidences AND which the screen ruled on. "
                    "Documentary provenance is not proof of statistical "
                    "independence; it is the strongest evidence available "
                    "without the construction code.",
        },
        "feature_derived_entries": {
            "names": sorted(derived), **der,
            "note": "a fail here would be a correct detection, not a false "
                    "positive, which is why they are excluded from q3",
        },
    }
    (OUT / "clean_subset_rate.json").write_text(json.dumps(report, indent=2))

    print(f"all published labels      : {all71['fail']}/{all71['entries']} fail")
    print(f"received a verdict        : {all71['fail']}/"
          f"{all71['received_a_verdict']} fail, Wilson upper "
          f"{report['q2_received_a_verdict']['wilson_upper']:.3f}")
    print(f"externally recorded       : {len(ext)} labels")
    print(f"  of those, ruled on      : {clean['received_a_verdict']}")
    print(f"  fail/warn/pass          : {clean['fail']}/{clean['warn']}/"
          f"{clean['pass']}")
    print(f"  Wilson upper on fail    : "
          f"{report['q3_documented_clean_and_ruled_on']['wilson_upper']:.3f}")
    print(f"feature-derived entries   : {der['entries']}, ruled on "
          f"{der['received_a_verdict']}, fail {der['fail']}")
    print(f"\nwrote {(OUT / 'clean_subset_rate.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
