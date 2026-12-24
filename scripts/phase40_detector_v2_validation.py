#!/usr/bin/env python3
"""Phase 40: does the revised detector catch what v1 missed, without new alarms?

Phase 37 exposed two misses and one false positive in the detector as first
committed:

  circular_weighted   ratio +0.645, warn only
  circular_noisy      ratio +0.428, passed outright
  honest_linear       ratio +0.905, failed -- a genuinely linear honest label

The first two share a cause. The calibration anchor was a single equal-weight,
noiseless composite, which is the most detectable circular label that exists.
Measuring a weighted or noisy leak against it understates the leak, because the
unit of measurement is larger than anything realistic. The revision calibrates
against the *median* of a three-shape panel -- equal-weight, randomly weighted,
and noisy -- so the unit is a typical circular label rather than the easiest.

The third is not a tuning problem and is not treated as one. A label built from
the features and a real outcome that genuinely depends on them linearly are
statistically indistinguishable given only X and y; the difference is causal.
It is measured and reported, not suppressed.

The test that matters is the pair: detections must rise while honest labels
stay quiet. A revision that improved detection by loosening the screen would be
worse than no revision.

Run:  python scripts/phase40_detector_v2_validation.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard                                    # noqa: E402
import phase37_operating_envelope as env                           # noqa: E402

OUT = ROOT / "outputs" / "phase40"
SEEDS = (42, 43, 44)

# verdicts recorded from the detector as first committed, for comparison
V1 = {"honest_independent": ("pass", -0.066), "honest_linear": ("fail", 0.905),
      "honest_nonlinear": ("pass", 0.237), "circular_linear": ("fail", 0.978),
      "circular_weighted": ("warn", 0.645), "circular_noisy": ("pass", 0.428)}

CONDITIONS = [
    ("honest_independent", False), ("honest_linear", False),
    ("honest_nonlinear", False), ("circular_linear", True),
    ("circular_weighted", True), ("circular_noisy", True),
    ("circular_quadratic", True), ("circular_interaction", True),
    ("circular_xor", True),
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"{'condition':<24}{'leaky':>7}{'ratio':>9}{'verdicts':>18}"
          f"{'fail':>6}   {'v1':>12}")
    print("-" * 82)

    for kind, leaky in CONDITIONS:
        ratios, verdicts = [], []
        for sd in SEEDS:
            rng = np.random.default_rng(sd)
            X = env.make_X(2000, 40, rng)
            y, _ = env.make_label(kind, X, rng, k=5, lam=1.0)
            if y is None:
                continue
            lg = LeakGuard(X, pd.Series(y).reset_index(drop=True), seeds=(sd,))
            lg.calibrated_spread()
            r = [x for x in lg.results if x.name == "calibrated_spread"][0]
            ratios.append(r.numbers.get("ratio"))
            verdicts.append(r.verdict)
        rr = [v for v in ratios if v is not None]
        mean = float(np.mean(rr)) if rr else float("nan")
        nfail = sum(v == "fail" for v in verdicts)
        prev = V1.get(kind)
        rows.append({"condition": kind, "leaky": leaky,
                     "mean_ratio": None if np.isnan(mean) else round(mean, 4),
                     "verdicts": verdicts, "n_fail": nfail, "n": len(verdicts),
                     "v1_verdict": prev[0] if prev else None,
                     "v1_ratio": prev[1] if prev else None})
        m = "n/a" if np.isnan(mean) else f"{mean:+.3f}"
        pv = f"{prev[0]}({prev[1]:+.2f})" if prev else "-"
        print(f"{kind:<24}{str(leaky):>7}{m:>9}{'/'.join(verdicts):>18}"
              f"{nfail}/{len(verdicts):<4}   {pv:>12}", flush=True)

    leak = [r for r in rows if r["leaky"]]
    hon = [r for r in rows if not r["leaky"]]
    det = sum(r["n_fail"] for r in leak); detn = sum(r["n"] for r in leak)
    fp = sum(r["n_fail"] for r in hon); fpn = sum(r["n"] for r in hon)
    print("\n" + "=" * 82)
    print(f"  circular conditions flagged : {det}/{detn}")
    print(f"  honest conditions flagged   : {fp}/{fpn}  (false positives)")
    hl = [r for r in rows if r["condition"] == "honest_linear"][0]
    print(f"  hard negative honest_linear : {hl['n_fail']}/{hl['n']} "
          f"flagged, ratio {hl['mean_ratio']} (v1: {hl['v1_ratio']})")
    print("\n  changes against the first committed detector:")
    for r in rows:
        if r["v1_verdict"] and r["verdicts"]:
            now = max(set(r["verdicts"]), key=r["verdicts"].count)
            if now != r["v1_verdict"]:
                print(f"    {r['condition']:<24} {r['v1_verdict']} -> {now}")

    (OUT / "detector_v2_validation.json").write_text(json.dumps({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Anchor is now the median of a three-shape panel (equal, "
                "weighted, noisy) rather than a single equal-weight composite. "
                "Thresholds are unchanged; only the unit of measurement moved.",
        "circular_flagged": f"{det}/{detn}", "honest_flagged": f"{fp}/{fpn}",
        "rows": rows}, indent=2))
    print(f"\nwrote {(OUT / 'detector_v2_validation.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
