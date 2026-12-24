#!/usr/bin/env python3
"""Phase 13: multiple-comparisons correction across every significance test reported.

The project runs many pairwise tests across separate experiments (leakage
conditions, modality ablation, audio-scaling, TF-IDF, feature hygiene, LLM-in-
model). Each experiment is internally a single planned comparison, but reported
together they form a family, and a reviewer is right to ask whether the findings
survive correction for that.

This collects every p-value actually computed and reported anywhere in the
project, applies Benjamini-Hochberg FDR (q = 0.05) and Bonferroni as a stricter
cross-check, and reports which conclusions change. Nothing here re-runs an
experiment; it re-evaluates the significance calls already made.

Run:  python scripts/phase13_multiple_comparisons.py
"""
from __future__ import annotations

import json
import pathlib
import sys
from datetime import datetime, timezone

from statsmodels.stats.multitest import multipletests

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase13"


def load(p):
    return json.loads((ROOT / p).read_text())


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tests: list[tuple[str, float]] = []

    p = load("outputs/phase3/leakage_audit.json")
    for k, v in p.get("significance_vs_honest", {}).items():
        tests.append((f"leakage.{k}", v["p"]))

    p = load("outputs/phase5/modality_ablation.json")
    for k, v in p.get("significance", {}).items():
        pv = v["p"] if v["p"] > 0 else 1e-300  # reported underflow to 0.0
        tests.append((f"modality.{k}", pv))

    p = load("outputs/phase5/audio_improvement.json")
    for k, v in p.get("tests", {}).items():
        if v["p"] == v["p"]:  # drop NaN (self-comparison artifact)
            tests.append((f"audio_scaling.{k}", v["p"]))

    p = load("outputs/phase6/tfidf_svd.json")
    tests.append(("tfidf.best_config_vs_handcrafted", p["verdict"]["p"]))

    p = load("outputs/phase9/feature_hygiene.json")
    tests.append(("readability_collapse.cost", p["readability_collapse"]["p"]))

    p = load("outputs/phase12/llm_in_model.json")
    for k, v in p.get("tests", {}).items():
        pv = v["p"] if v["p"] > 0 else 1e-300
        tests.append((f"llm_in_model.{k}", pv))

    p = load("outputs/phase14/gap_leakage_price.json")
    h = p["headline"]
    tests.append(("gap_leakage.accuracy", h["accuracy_ttest"]["p"]))
    tests.append(("gap_leakage.qwk", h["qwk_ttest"]["p"]))

    p = load("outputs/phase18/collinearity_fix.json")
    tests.append(("collinearity_fix.accuracy", p["accuracy_p"]))
    tests.append(("collinearity_fix.qwk", p["qwk_p"]))

    names = [n for n, _ in tests]
    pvals = [v for _, v in tests]
    print(f"{len(tests)} reported significance tests collected\n")

    bh_rej, bh_adj, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
    bonf_rej, bonf_adj, _, _ = multipletests(pvals, alpha=0.05, method="bonferroni")

    rows = []
    flips = []
    for name, raw, br, ba, bor, boa in zip(names, pvals, bh_rej, bh_adj,
                                           bonf_rej, bonf_adj):
        raw_sig = raw < 0.05
        rows.append({"test": name, "raw_p": raw, "raw_significant": raw_sig,
                     "bh_fdr_p": round(float(ba), 6), "bh_significant": bool(br),
                     "bonferroni_p": round(float(boa), 6),
                     "bonferroni_significant": bool(bor)})
        if raw_sig and not br:
            flips.append(name)
        print(f"  {'SIG' if raw_sig else '   '} raw={raw:.2e}  "
              f"BH={'SIG' if br else 'n.s.'} (q={ba:.4f})  "
              f"Bonf={'SIG' if bor else 'n.s.'} (p={boa:.4f})  {name}")

    print(f"\nfindings significant before correction but NOT after BH-FDR: "
          f"{len(flips)}")
    for f in flips:
        print(f"  FLIPPED: {f}")

    key_findings = ["leakage.C_circular_label", "leakage.B_reaction_markers",
                    "modality.fused_vs_text", "llm_in_model.llm_vs_readability_alone",
                    "audio_scaling.best_fused_vs_text", "gap_leakage.qwk"]
    print("\nheadline findings, correction-robustness:")
    by_name = {r["test"]: r for r in rows}
    for k in key_findings:
        if k in by_name:
            r = by_name[k]
            print(f"  {k:<42} BH {'holds' if r['bh_significant'] else 'DOES NOT HOLD'}"
                  f"   Bonferroni {'holds' if r['bonferroni_significant'] else 'DOES NOT HOLD'}")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_tests": len(tests), "family_alpha": 0.05,
        "method": "Benjamini-Hochberg FDR, cross-checked with Bonferroni",
        "results": rows,
        "n_flipped_by_bh": len(flips), "flipped_tests": flips,
        "note": ("Tests are pooled across independently designed experiments, "
                 "each a single planned comparison within its own analysis; "
                 "pooling them into one family is a conservative additional "
                 "check beyond what each experiment's own design required."),
    }
    (OUT / "multiple_comparisons.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {(OUT/'multiple_comparisons.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
