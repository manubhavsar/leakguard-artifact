#!/usr/bin/env python3
"""Phase 56: the default one-sided rule against the composite, same sealed suite.

Phases 50 and 54 evaluated two decision rules on the identical thirty held-out
datasets with the identical six leak families and the identical thresholds.
Phase 50 used the default calibrated ratio; phase 54 used the composite, which
takes the largest of the marginal statistic, the family spread and the
sign-flipped spread, each calibrated against the same anchor panel.

Neither rule was tuned on these datasets. This script joins the two result
files and reports the trade-off: what the broader rule recovers in the families
the default cannot see, and what it costs on published labels.
"""
from __future__ import annotations

import json
import pathlib
from collections import OrderedDict

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase56"
FAMILIES = ["equal", "weighted", "narrow", "quadratic", "interaction", "rank"]
IN_PANEL = {"equal": True, "weighted": True, "narrow": False,
            "quadratic": False, "interaction": False, "rank": False}


def load(p: pathlib.Path) -> dict:
    return json.loads(p.read_text())


def index(res: dict) -> dict:
    return {r["name"]: r for r in res["rows"] if r.get("status") == "ok"}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    dflt = load(ROOT / "outputs" / "phase50" / "family_holdout.json")
    comp = load(ROOT / "outputs" / "phase54" / "family_holdout_composite.json")
    assert dflt["manifest_ids_sha256"] == comp["manifest_ids_sha256"], \
        "the two runs do not share a manifest"

    A, B = index(dflt), index(comp)
    shared = sorted(set(A) & set(B))

    def fam_hits(idx: dict, names: list[str], fam: str) -> tuple[int, int]:
        hit = dec = 0
        for n in names:
            f = idx[n].get("families", {}).get(fam)
            if not f or f.get("status") != "ok":
                continue
            if f.get("inconclusive"):
                continue
            dec += 1
            hit += bool(f.get("detects"))
        return hit, dec

    # published-label behaviour
    fa_d = sorted(n for n in shared if A[n].get("honest_verdict") == "fail")
    fa_c = sorted(n for n in shared if B[n].get("honest_verdict") == "fail")
    clean_c = [n for n in shared if B[n].get("honest_verdict") == "pass"]

    table = OrderedDict()
    for fam in FAMILIES:
        hd, dd = fam_hits(A, shared, fam)
        hc, dc = fam_hits(B, shared, fam)
        hcc, dcc = fam_hits(B, clean_c, fam)
        table[fam] = {
            "in_anchor_panel": IN_PANEL[fam],
            "default_detected": hd, "default_decidable": dd,
            "composite_detected": hc, "composite_decidable": dc,
            "composite_detected_on_clean": hcc,
            "composite_decidable_on_clean": dcc,
        }

    tot_d = sum(v["default_detected"] for v in table.values())
    tot_dd = sum(v["default_decidable"] for v in table.values())
    tot_c = sum(v["composite_detected"] for v in table.values())
    tot_cd = sum(v["composite_decidable"] for v in table.values())
    blind = [f for f in FAMILIES if table[f]["default_detected"] == 0]
    rec = sum(table[f]["composite_detected"] for f in blind)

    print(f"shared datasets: {len(shared)}\n")
    hdr = (f"{'family':<13}{'panel':>7}{'default':>12}{'composite':>12}"
           f"{'comp|clean':>12}")
    print(hdr); print("-" * len(hdr))
    for fam, v in table.items():
        print(f"{fam:<13}{'yes' if v['in_anchor_panel'] else 'no':>7}"
              f"{v['default_detected']:>7}/{v['default_decidable']:<4}"
              f"{v['composite_detected']:>7}/{v['composite_decidable']:<4}"
              f"{v['composite_detected_on_clean']:>7}/"
              f"{v['composite_decidable_on_clean']:<4}")
    print("-" * len(hdr))
    print(f"{'all six':<13}{'':>7}{tot_d:>7}/{tot_dd:<4}{tot_c:>7}/{tot_cd:<4}")
    print()
    print(f"  families invisible to the default : {len(blind)} "
          f"({', '.join(blind)})")
    print(f"  leaks the composite recovers there: {rec}")
    print(f"  false fails, default              : {len(fa_d)}/{len(shared)}"
          f"  {fa_d}")
    print(f"  false fails, composite            : {len(fa_c)}/{len(shared)}"
          f"  {fa_c}")

    summary = {
        "shared_datasets": len(shared),
        "families": table,
        "default_total_detected": tot_d, "default_total_decidable": tot_dd,
        "composite_total_detected": tot_c,
        "composite_total_decidable": tot_cd,
        "default_blind_families": blind,
        "composite_recovers_in_blind_families": rec,
        "default_false_fails": len(fa_d),
        "composite_false_fails": len(fa_c),
        "default_false_fail_names": fa_d,
        "composite_false_fail_names": fa_c,
        "manifest_ids_sha256": dflt["manifest_ids_sha256"],
    }
    (OUT / "rule_comparison.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {(OUT / 'rule_comparison.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
