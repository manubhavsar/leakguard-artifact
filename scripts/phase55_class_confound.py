"""Phase 55 -- is the zero-false-fail result an artifact of class structure?

A reviewer raised a specific threat to the false-alarm claim. The anchor is a
balanced three-class tertile label, while the published labels in the suite
vary from binary to twenty-six classes and are often imbalanced. Accuracy gaps
compress on binary imbalanced problems, so a `pass` on a published label might
reflect its class structure rather than evidence about its construction. If
that were so, the zero false fails would be partly structural and would not
transfer to benchmarks with different class counts.

The threat is testable without new runs: if class structure drives the ratio,
the ratio on published labels should track the class count. It does not.

Reads outputs/phase36/wide_audit_v2.json. Nothing is refitted.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase55"
FAIL_THRESHOLD = 0.75


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads((ROOT / "outputs/phase36/wide_audit_v2.json").read_text())["rows"]
    dec = [r for r in rows if r["ratio_honest"] is not None and r.get("n_classes")]

    nc = np.array([r["n_classes"] for r in dec], float)
    rh = np.array([r["ratio_honest"] for r in dec], float)
    rc = np.array([r["ratio_circ"] for r in dec], float)
    anchor = np.array([r["anchor_spread"] for r in dec], float)

    tests = {}
    for name, v in (("published_label_ratio", rh),
                    ("planted_label_ratio", rc),
                    ("anchor_spread", anchor)):
        rho, p = stats.spearmanr(nc, v)
        tests[name] = {"spearman_rho_vs_n_classes": round(float(rho), 4),
                       "p": round(float(p), 4)}

    binary = nc == 2
    u, pu = stats.mannwhitneyu(rh[binary], rh[~binary])
    rep = {
        "n_decidable_with_class_counts": len(dec),
        "class_counts_present": sorted({int(x) for x in nc}),
        "association_tests": tests,
        "binary_vs_multiclass": {
            "n_binary": int(binary.sum()),
            "n_multiclass": int((~binary).sum()),
            "mean_published_ratio_binary": round(float(rh[binary].mean()), 4),
            "mean_published_ratio_multiclass": round(float(rh[~binary].mean()), 4),
            "mann_whitney_p": round(float(pu), 4),
        },
        "max_published_label_ratio": round(float(rh.max()), 4),
        "fail_threshold": FAIL_THRESHOLD,
        "margin_to_threshold": round(FAIL_THRESHOLD - float(rh.max()), 4),
        "conclusion": ("No association between class count and the ratio on "
                       "published labels, and no difference between binary and "
                       "multiclass entries. The highest published-label ratio "
                       "observed is well below the fail threshold, so the "
                       "zero-false-fail result is not a set of near misses "
                       "held up by class structure."),
    }
    (OUT / "class_confound.json").write_text(json.dumps(rep, indent=1))

    print(f"decidable entries with class counts : {len(dec)}")
    print(f"class counts present                : {rep['class_counts_present']}")
    for k, v in tests.items():
        print(f"  {k:24s} rho={v['spearman_rho_vs_n_classes']:+.3f}  "
              f"p={v['p']:.3f}")
    b = rep["binary_vs_multiclass"]
    print(f"  binary {b['n_binary']} vs multiclass {b['n_multiclass']}: "
          f"means {b['mean_published_ratio_binary']:+.3f} / "
          f"{b['mean_published_ratio_multiclass']:+.3f}, p={b['mann_whitney_p']:.3f}")
    print(f"  highest published-label ratio       : "
          f"{rep['max_published_label_ratio']:+.3f} against a {FAIL_THRESHOLD} "
          f"threshold (margin {rep['margin_to_threshold']:+.3f})")
    print(f"\nwrote {OUT / 'class_confound.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
