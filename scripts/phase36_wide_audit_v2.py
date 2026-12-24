#!/usr/bin/env python3
"""Phase 36: the transfer test on a much wider and more varied suite.

Phase 30 ran 26 benchmarks and the detection rate fell relative to the first
ten, which is what an honest transfer test looks like when the suite stops
being convenient. This extends the suite again, deliberately including regimes
the check is expected to struggle with: very wide matrices, very sparse ones,
severe class imbalance, tiny samples, and near-duplicate feature blocks.

Nothing is fitted here. Every threshold is the value committed in leakguard.py
before any of these datasets existed, so adding data can only change the
estimate, never the detector.

Two rules that cost us coverage and are kept anyway:

  no dataset is dropped for its result   A benchmark that produces an awkward
                                         verdict is reported with the rest.
                                         Selecting the evaluation set on the
                                         outcome is the error this paper
                                         documents, committed one level up.

  refusal is not detection               Where a known-circular anchor cannot
                                         move the model families, the check
                                         returns inconclusive. Those are
                                         reported separately and counted
                                         neither way.

Results are written after every dataset, so an interrupted run still reports
what it measured.

Run:  python scripts/phase36_wide_audit_v2.py [--limit N] [--skip-done]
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
from leakguard import LeakGuard, tertiles                          # noqa: E402

OUT = ROOT / "outputs" / "phase36"
SEED = 42
MAX_N = 2500
MAX_P = 400

# Already covered by phase 30; excluded so the suites can be pooled cleanly.
ALREADY = {
    "iris", "wine", "breast_cancer", "diabetes", "digits", "california_housing",
    "covtype", "olivetti_faces", "20newsgroups", "synthetic_control", "adult",
    "credit-g", "spambase", "phoneme", "vehicle", "segment", "satimage",
    "optdigits", "mfeat-fourier", "wine-quality-white", "electricity",
    "banknote", "kc1", "pc3", "ilpd", "blood-transfusion",
}

# Chosen for spread of domain and shape, not for expected performance.
CANDIDATES = [
    ("sonar", 40), ("ionosphere", 59), ("waveform", 60), ("tic-tac-toe", 50),
    ("mfeat-karhunen", 16), ("mfeat-zernike", 22), ("mfeat-morphological", 18),
    ("mfeat-factors", 12), ("mfeat-pixel", 20), ("pendigits", 32),
    ("letter", 6), ("wine-quality-red", 40691), ("kc2", 1063), ("pc1", 1068),
    ("pc4", 1049), ("jm1", 1053), ("climate", 1467), ("steel-plates", 1504),
    ("qsar-biodeg", 1494), ("wdbc", 1510), ("banana", 1460), ("churn", 40701),
    ("cardiotocography", 1466), ("eeg-eye-state", 1471), ("madelon", 1485),
    ("scene", 312), ("musk", 1116), ("hill-valley", 1479), ("ozone", 1487),
    ("mammography", 310), ("wall-robot", 1497), ("yeast", 181),
    ("cnae-9", 1468), ("semeion", 1501), ("gina", 1038), ("sylvine", 41146),
    ("philippine", 41145), ("nomao", 1486), ("vowel", 307), ("splice", 46),
    ("kr-vs-kp", 3), ("mushroom", 24), ("abalone", 183), ("page-blocks", 30),
    ("optdigits-2", 980), ("texture", 40499), ("robot-nav", 1526),
    ("first-order", 1475), ("gas-drift", 1476), ("har", 1478),
    ("isolet", 300), ("micro-mass", 1515), ("arrhythmia", 5),
    ("dermatology", 35), ("libras", 299), ("plants-texture", 1493),
]


def circular_label(X: pd.DataFrame, k: int = 5, classes: int = 3):
    """The leak a researcher builds by accident: z-score a few of the model's
    own columns, sum, cut at tertiles. Deterministic in X."""
    rng = np.random.default_rng(SEED)
    cols = list(rng.choice(X.columns, size=min(k, X.shape[1]), replace=False))
    z = (X[cols] - X[cols].mean()) / X[cols].std().replace(0, 1)
    y = tertiles(z.sum(axis=1).fillna(0.0),
                 labels=tuple(f"C{i}" for i in range(classes)))
    return y, cols


def load(did: int):
    d = fetch_openml(data_id=did, as_frame=True, parser="auto")
    X = d.data.select_dtypes(include=[np.number]).copy()
    y = pd.Series(d.target).astype(str)
    keep = X.notna().all(axis=1) & y.notna()
    X, y = X[keep], y[keep]
    X = X.loc[:, X.std() > 0]
    if X.shape[1] < 4 or len(X) < 120 or y.nunique() < 2 or y.nunique() > 40:
        raise ValueError("unusable after cleaning")
    rng = np.random.default_rng(SEED)
    if len(X) > MAX_N:
        idx = rng.choice(len(X), MAX_N, replace=False)
        X, y = X.iloc[idx], y.iloc[idx]
    if X.shape[1] > MAX_P:
        X = X.iloc[:, :MAX_P]
    return X.reset_index(drop=True), y.reset_index(drop=True)


def audit(X, y):
    lg = LeakGuard(X, y, seeds=(SEED,))
    lg.model_family_spread()
    lg.calibrated_spread()
    v = {r.name: r for r in lg.results}
    return (v["model_family_spread"].verdict,
            v["calibrated_spread"].verdict,
            v["calibrated_spread"].numbers.get("ratio"),
            v["calibrated_spread"].numbers.get("anchor_spread"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=len(CANDIDATES))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "wide_audit_v2.json"

    rows, skipped = [], []
    print(f"{'dataset':<22}{'n':>6}{'p':>6}  {'raw c/h':>12}{'calib c/h':>26}  {'det':>5}")
    print("-" * 88)

    for name, did in CANDIDATES[:args.limit]:
        if name in ALREADY:
            continue
        t0 = time.time()
        try:
            X, y_h = load(did)
        except Exception as exc:                                   # noqa: BLE001
            skipped.append({"dataset": name, "reason": type(exc).__name__})
            print(f"{name:<22}  skipped ({type(exc).__name__})", flush=True)
            continue
        y_c, planted = circular_label(X)
        if y_c is None:
            skipped.append({"dataset": name, "reason": "circular label not constructible"})
            print(f"{name:<22}  skipped (anchor not constructible)", flush=True)
            continue
        try:
            rc, cc, ratio_c, anch_c = audit(X, y_c.reset_index(drop=True))
            rh, ch, ratio_h, anch_h = audit(X, y_h)
        except Exception as exc:                                   # noqa: BLE001
            skipped.append({"dataset": name, "reason": type(exc).__name__})
            print(f"{name:<22}  FAILED {type(exc).__name__}", flush=True)
            continue

        incon = "inconclusive" in (cc, ch) or "skipped" in (cc, ch)
        det_cal = (cc == "fail") and (ch == "pass")
        det_raw = (rc == "fail") and (rh == "pass")
        rows.append({"dataset": name, "data_id": did, "n": int(len(X)),
                     "p": int(X.shape[1]), "n_classes": int(y_h.nunique()),
                     "planted": planted,
                     "raw_circ": rc, "raw_honest": rh,
                     "cal_circ": cc, "cal_honest": ch,
                     "ratio_circ": ratio_c, "ratio_honest": ratio_h,
                     "anchor_spread": anch_c,
                     "raw_detects": bool(det_raw),
                     "cal_detects": bool(det_cal),
                     "inconclusive": bool(incon),
                     "false_alarm": bool(ch == "fail"),
                     "seconds": round(time.time() - t0, 1)})
        print(f"{name:<22}{len(X):>6}{X.shape[1]:>6}  {rc+'/'+rh:>12}"
              f"{cc+'/'+ch:>26}  {('YES' if det_cal else '.'):>5}", flush=True)

        n = len(rows)
        dec = [r for r in rows if not r["inconclusive"]]
        dest.write_text(json.dumps({
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "note": "Thresholds frozen at committed values; nothing is fitted "
                    "here. No dataset dropped on the basis of its result. "
                    "Disjoint from the phase-30 suite so the two can be pooled.",
            "n_benchmarks": n,
            "calibrated_detects": sum(r["cal_detects"] for r in rows),
            "raw_detects": sum(r["raw_detects"] for r in rows),
            "inconclusive": sum(r["inconclusive"] for r in rows),
            "decidable": len(dec),
            "detected_when_decidable": sum(r["cal_detects"] for r in dec),
            "false_alarms": sum(r["false_alarm"] for r in rows),
            "skipped": skipped, "rows": rows}, indent=2))

    n = len(rows)
    dec = [r for r in rows if not r["inconclusive"]]
    print("\n" + "=" * 88)
    print(f"  benchmarks audited        : {n}   (skipped {len(skipped)})")
    print(f"  calibrated detections     : {sum(r['cal_detects'] for r in rows)}/{n}")
    print(f"  raw fixed threshold       : {sum(r['raw_detects'] for r in rows)}/{n}")
    print(f"  inconclusive (refused)    : {sum(r['inconclusive'] for r in rows)}")
    print(f"  detected when decidable   : "
          f"{sum(r['cal_detects'] for r in dec)}/{len(dec)}")
    print(f"  FALSE ALARMS on honest    : {sum(r['false_alarm'] for r in rows)}")
    print(f"\nwrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
