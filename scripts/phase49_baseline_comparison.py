"""Phase 49 -- the baseline comparison, scored where each screen claims to work.

Phase 38 asked whether the model-family spread beats the screens a practitioner
already reaches for, and scored every screen on all 71 benchmarks. On that
basis the strongest single-feature Spearman correlation (0.851) edges out the
family spread (0.807).

That comparison charges the screen for the 33 benchmarks on which it declines
to answer. The refusal is not an error: where a known-circular anchor moves the
model families by less than tau = 0.02 the calibrated ratio would divide by
noise, so the check returns `inconclusive`. What matters is that this is a
property of X and the anchor panel alone. It is decided before the observed
label is consulted, so restricting the comparison to the benchmarks where the
screen claims resolution is not selection on the outcome.

This script scores every screen on exactly that subset, and adds the statistic
the library actually ships -- the anchor-calibrated ratio R -- which phase 38
did not include in its summary.

Inputs are the stored outputs of phase 36 (calibrated ratios and anchor
spreads) and phase 38 (the baseline scores). Nothing is refitted.

Run:  python scripts/phase49_baseline_comparison.py
Writes outputs/phase49/baseline_comparison.json
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase49"
BOOT = 2000
SEED = 0

PRETTY = {
    "max_abs_corr": "strongest single-feature Spearman",
    "max_mutual_info": "strongest single-feature mutual information",
    "best_single_auc": "best single-feature AUC",
    "best_stump": "best single-feature decision stump",
    "linear_accuracy": "linear accuracy (`too good to be true')",
    "linear_minus_forest": "linear minus random forest",
    "linear_minus_boosting": "linear minus gradient boosting",
    "importance_concentration": "random-forest importance concentration",
    "family_spread": "model-family spread S",
    "calibrated_ratio": "calibrated ratio R (shipped)",
}
OURS = {"family_spread", "calibrated_ratio",
        "linear_minus_forest", "linear_minus_boosting"}


def auc_ci(circ, honest, rng):
    """AUC of separating the circular-label scores from the published-label
    scores, with a paired bootstrap over datasets."""
    c = np.asarray(circ, float)
    h = np.asarray(honest, float)
    n = len(c)
    y = np.r_[np.ones(n), np.zeros(n)]
    point = roc_auc_score(y, np.r_[c, h])
    boot = []
    for _ in range(BOOT):
        i = rng.integers(0, n, n)
        try:
            boot.append(roc_auc_score(y, np.r_[c[i], h[i]]))
        except ValueError:
            pass
    return (round(float(point), 4),
            [round(float(np.percentile(boot, 2.5)), 4),
             round(float(np.percentile(boot, 97.5)), 4)])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    p36 = json.loads((ROOT / "outputs/phase36/wide_audit_v2.json").read_text())
    p38 = json.loads((ROOT / "outputs/phase38/baselines_full.json").read_text())

    ratio = {r["dataset"]: (r["ratio_circ"], r["ratio_honest"])
             for r in p36["rows"]}
    base = {r["dataset"]: r for r in p38["rows"]}

    # decidable: the anchor panel had resolution, judged on X alone
    decidable = sorted(d for d, (c, h) in ratio.items()
                       if c is not None and h is not None and d in base)
    rng = np.random.default_rng(SEED)

    stats = list(base[decidable[0]]["circular"].keys())
    rows = []
    for st in stats:
        pt, ci = auc_ci([base[d]["circular"][st] for d in decidable],
                        [base[d]["honest"][st] for d in decidable], rng)
        rows.append({"statistic": st, "label": PRETTY.get(st, st),
                     "ours": st in OURS, "separation_auc": pt, "ci95": ci})
    pt, ci = auc_ci([ratio[d][0] for d in decidable],
                    [ratio[d][1] for d in decidable], rng)
    rows.append({"statistic": "calibrated_ratio",
                 "label": PRETTY["calibrated_ratio"], "ours": True,
                 "separation_auc": pt, "ci95": ci})
    rows.sort(key=lambda r: -r["separation_auc"])

    all71 = {k: v for k, v in p38["summary"].items()}
    report = {
        "n_decidable": len(decidable),
        "decidable_datasets": decidable,
        "note": ("Separation AUC on the benchmarks where the screen claims "
                 "resolution. Decidability depends on X and the anchor panel "
                 "only and is fixed before the observed label is read, so this "
                 "is not selection on the outcome. Every screen is scored on "
                 "the same datasets."),
        "on_decidable": rows,
        "on_all_71_from_phase38": all71,
        "bootstrap_draws": BOOT, "seed": SEED,
    }
    (OUT / "baseline_comparison.json").write_text(json.dumps(report, indent=1))

    print(f"Scored on the {len(decidable)} benchmarks where the screen "
          f"returns a verdict\n")
    print(f"{'screen':44s}{'AUC':>7}{'95% CI':>18}")
    print("-" * 70)
    for r in rows:
        mark = "*" if r["ours"] else " "
        print(f"{mark} {r['label'][:42]:42s}{r['separation_auc']:>7.3f}"
              f"   [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]")
    print("-" * 70)
    print("* = this paper's statistic or a variant of it\n")
    print("For contrast, phase 38 scored on all 71 including the 33 refusals:")
    for k in ("max_abs_corr", "family_spread", "linear_minus_forest"):
        print(f"    {PRETTY[k]:42s}{all71[k]['separation_auc']:>7.3f}")
    print(f"\nwrote {OUT / 'baseline_comparison.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
