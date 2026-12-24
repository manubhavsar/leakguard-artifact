#!/usr/bin/env python3
"""Phase 35: how often does the screen cry wolf on a real benchmark?

Every positive this project reports is a circular label we planted ourselves,
which is the honest weakness of the evidence: it shows the detector finds the
leaks we build, not the leaks that exist. The false-positive rate has no such
problem. It needs only a benchmark's own real label, so it measures the
property practitioners actually care about -- whether a screen can be left
switched on without burying them in spurious alarms.

It is also the cheapest claim to scale. One label per dataset instead of two,
no planting, no localisation. So this runs the knowledge-free audit across as
many public benchmarks as time allows and reports the rate with a confidence
interval rather than a bare count.

Rules, unchanged and unfavourable:

  thresholds frozen    Every cut-off is the one committed in leakguard.py.
  nothing excluded     A dataset is not dropped because the result is awkward.
                       Failures to load are reported separately from failures
                       to stay quiet.
  incremental          Results are written after every dataset, so a run that
                       is interrupted still reports what it measured.

Run:  python scripts/phase35_false_positive_sweep.py [--limit 60]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard                                   # noqa: E402

OUT = ROOT / "outputs" / "phase35"
SEED = 42
MAX_N = 2000
MAX_P = 200

# Public classification benchmarks spanning domains, shapes and provenance.
# Chosen before any result was seen; none is dropped for being inconvenient.
CANDIDATES = [
    ("credit-g", 31), ("diabetes-uci", 37), ("spambase", 44), ("vehicle", 54),
    ("tic-tac-toe", 50), ("sonar", 40), ("ionosphere", 59), ("waveform", 60),
    ("segment", 40984), ("satimage", 182), ("optdigits", 28),
    ("mfeat-fourier", 14), ("mfeat-karhunen", 16), ("mfeat-zernike", 22),
    ("mfeat-morphological", 18), ("pendigits", 32), ("letter", 6),
    ("wine-quality-white", 40498), ("wine-quality-red", 40691),
    ("electricity", 151), ("banknote", 1462), ("kc1", 1067), ("kc2", 1063),
    ("pc1", 1068), ("pc3", 1050), ("pc4", 1049), ("jm1", 1053),
    ("ilpd", 1480), ("blood-transfusion", 1464), ("climate", 1467),
    ("steel-plates", 1504), ("phoneme", 1489), ("qsar-biodeg", 1494),
    ("wdbc", 1510), ("banana", 1460), ("wilt", 40983), ("churn", 40701),
    ("analcatdata", 458), ("cardiotocography", 1466), ("first-order", 1475),
    ("eeg-eye-state", 1471), ("madelon", 1485), ("scene", 312),
    ("musk", 1116), ("hill-valley", 1479), ("ozone", 1487),
    ("mammography", 310), ("wall-robot", 1497), ("thyroid-allbp", 40474),
    ("yeast", 181), ("cnae-9", 1468), ("semeion", 1501), ("gina", 1038),
    ("sylvine", 41146), ("philippine", 41145), ("christine", 41142),
    ("nomao", 1486), ("adult", 1590), ("higgs-small", 23512),
    ("connect-4", 40668),
]


def load(did: int):
    d = fetch_openml(data_id=did, as_frame=True, parser="auto")
    X = d.data.select_dtypes(include=[np.number]).copy()
    y = pd.Series(d.target).astype(str)
    keep = X.notna().all(axis=1) & y.notna()
    X, y = X[keep], y[keep]
    X = X.loc[:, X.std() > 0]
    if X.shape[1] < 4 or len(X) < 150 or y.nunique() < 2 or y.nunique() > 30:
        raise ValueError("unusable after cleaning")
    rng = np.random.default_rng(SEED)
    if len(X) > MAX_N:
        idx = rng.choice(len(X), MAX_N, replace=False)
        X, y = X.iloc[idx], y.iloc[idx]
    if X.shape[1] > MAX_P:
        X = X.iloc[:, :MAX_P]
    return X.reset_index(drop=True), y.reset_index(drop=True)


def wilson(k: int, n: int, z: float = 1.96):
    """Wilson interval; sane at k=0, unlike the normal approximation."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=len(CANDIDATES))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "false_positive_sweep.json"

    rows, skipped = [], []
    print(f"{'dataset':<24}{'n':>6}{'p':>5}  {'spread':>9} {'calibrated':>22}  {'ALARM':>6}")
    print("-" * 82)

    for name, did in CANDIDATES[:args.limit]:
        t0 = time.time()
        try:
            X, y = load(did)
        except Exception as exc:                                   # noqa: BLE001
            skipped.append({"dataset": name, "reason": type(exc).__name__})
            print(f"{name:<24}  skipped ({type(exc).__name__})", flush=True)
            continue
        try:
            lg = LeakGuard(X, y, seeds=(SEED,))
            lg.model_family_spread()
            lg.calibrated_spread()
            v = {r.name: r for r in lg.results}
            raw = v["model_family_spread"]
            cal = v["calibrated_spread"]
            # An alarm on a real label is a false positive unless that label is
            # genuinely circular, which for a curated public benchmark is the
            # far less likely explanation.
            alarm = (raw.verdict == "fail") or (cal.verdict == "fail")
            rows.append({
                "dataset": name, "data_id": did, "n": int(len(X)),
                "p": int(X.shape[1]), "n_classes": int(y.nunique()),
                "raw_verdict": raw.verdict,
                "raw_spread": raw.numbers.get("spread_linear_minus_flexible"),
                "calibrated_verdict": cal.verdict,
                "calibrated_ratio": cal.numbers.get("ratio"),
                "false_alarm": bool(alarm),
                "seconds": round(time.time() - t0, 1)})
            print(f"{name:<24}{len(X):>6}{X.shape[1]:>5}  "
                  f"{raw.verdict:>9} {cal.verdict:>13}"
                  f"{str(cal.numbers.get('ratio')):>9}  "
                  f"{'FALSE+' if alarm else '.':>6}", flush=True)
        except Exception as exc:                                   # noqa: BLE001
            skipped.append({"dataset": name, "reason": type(exc).__name__})
            print(f"{name:<24}  FAILED {type(exc).__name__}", flush=True)

        n = len(rows)
        k = sum(r["false_alarm"] for r in rows)
        lo, hi = wilson(k, n)
        dest.write_text(json.dumps({
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "note": "Real labels only. An alarm here is a false positive unless "
                    "the benchmark's own label is genuinely circular. Thresholds "
                    "frozen at the committed values; no dataset excluded on the "
                    "basis of its result.",
            "n_datasets": n, "n_false_alarms": k,
            "false_alarm_rate": round(k / n, 4) if n else None,
            "wilson_95ci": [round(lo, 4), round(hi, 4)],
            "inconclusive": sum(1 for r in rows
                                if r["calibrated_verdict"] == "inconclusive"),
            "skipped": skipped, "rows": rows}, indent=2))

    n = len(rows); k = sum(r["false_alarm"] for r in rows)
    lo, hi = wilson(k, n)
    print("\n" + "=" * 82)
    print(f"  benchmarks audited     : {n}   (skipped {len(skipped)})")
    print(f"  false alarms           : {k}")
    print(f"  false-alarm rate       : {k/max(n,1):.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    print(f"  inconclusive (refusals): "
          f"{sum(1 for r in rows if r['calibrated_verdict']=='inconclusive')}")
    if k:
        print(f"  fired on: {[r['dataset'] for r in rows if r['false_alarm']]}")
    print(f"\nwrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
