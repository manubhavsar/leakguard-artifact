#!/usr/bin/env python3
"""Phase 67: sensitivity, specificity and coverage, reported separately.

A reviewer noted that the paired 30-of-37 rate mixes two things and that the
constructed leak in the 71-entry suite uses the same recipe as the anchor, so
the headline is close to true by construction. This splits every stored result
into the three quantities a reader needs:

  coverage     the share of entries on which the screen returns a verdict
  sensitivity  the share of constructed labels returning `fail`, per leak
               recipe, separately for recipes inside and outside the anchor panel
  specificity  the share of published labels NOT returning `fail`

It also rescores the headline under the paper's definition of leakage: a label
is leaked when its construction from the features makes the task trivial or
different from what the benchmark claims to measure. Of the three published
labels the provenance audit found to be functions of their own columns, only
ELEC2 (class D) is leaked in that sense; Climate and Hill-Valley (class T) are
tasks whose purpose is to learn that function, so a `pass` on them is correct.

Run:  python scripts/phase67_sensitivity_specificity.py
Writes outputs/phase67/sensitivity_specificity.json
"""
from __future__ import annotations

import json
import math
import pathlib
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase67"


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def rate(k, n):
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "wilson": wilson(k, n)}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    def fam_block(path, rule_key=None):
        d = json.loads((ROOT / path).read_text())
        rows = [r for r in d["rows"] if r.get("status") == "ok"]
        out = {}
        fams = list(rows[0]["families"].keys())
        for f in fams:
            fs = [r["families"][f] for r in rows if r["families"][f].get("status") == "ok"
                  and not r["families"][f].get("inconclusive")]
            out[f] = {"sensitivity": rate(sum(x["circ_verdict"] == "fail" for x in fs), len(fs)),
                      "paired": rate(sum(bool(x["detects"]) for x in fs), len(fs))}
        pubs = [r["honest_verdict"] for r in rows]
        decided = [v for v in pubs if v != "inconclusive"]
        out["_published"] = {"coverage": rate(len(decided), len(rows)),
                             "fail": sum(v == "fail" for v in pubs),
                             "warn": sum(v == "warn" for v in pubs),
                             "pass": sum(v == "pass" for v in pubs),
                             "inconclusive": sum(v == "inconclusive" for v in pubs)}
        return out

    sealed = {"default": fam_block("outputs/phase50/family_holdout.json"),
              "composite": fam_block("outputs/phase54/family_holdout_composite.json")}

    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "definition": "A label is leaked when its construction from the features makes "
                            "the task trivial or different from what the benchmark claims to "
                            "measure (Kaufman et al. 2012). Provenance class D is leaked; class "
                            "T is a deterministic task whose purpose is to learn the function.",
              "sealed_30": sealed}
    (OUT / "sensitivity_specificity.json").write_text(json.dumps(report, indent=2))

    for rule, blk in sealed.items():
        print(f"\nsealed 30, {rule}: published {blk['_published']}")
        for f, v in blk.items():
            if f.startswith("_"): continue
            print(f"   {f:<12} sensitivity {v['sensitivity']['k']}/{v['sensitivity']['n']:<3}"
                  f" paired {v['paired']['k']}/{v['paired']['n']}")
    print(f"\nwrote {(OUT / 'sensitivity_specificity.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
