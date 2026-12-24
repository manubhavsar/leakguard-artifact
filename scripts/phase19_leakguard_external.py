#!/usr/bin/env python3
"""Phase 19: does the leakage detector work off this corpus?

Sec 7 claims the model-family spread detector is portable. That claim was
validated on one dataset -- ours -- which is exactly the kind of evidence this
paper spends its length complaining about.

The test does not need a second engagement corpus, and that is the point.
Validating a *detector* needs only datasets where ground truth can be
established by construction: take any public benchmark, keep its real label
as the honest condition, then build a circular label from its own features
the way a researcher accidentally would -- z-score a handful of columns, sum
them, cut at quantiles. The honest condition should pass and the circular one
should fail, on data with no connection to TED, to speech, or to engagement.

Five public benchmarks, spanning medicine, chemistry, images, demography and
a synthetic control, none of them ours. If the detector only works on the
corpus it was designed against, this is where that shows up.

Run:  python scripts/phase19_leakguard_external.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.datasets import (fetch_20newsgroups_vectorized, fetch_california_housing,
                              fetch_covtype, fetch_olivetti_faces,
                              load_breast_cancer, load_diabetes, load_digits,
                              load_iris, load_wine, make_classification)

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard, SPREAD_FAIL, SPREAD_WARN, tertiles  # noqa: E402

OUT = ROOT / "outputs" / "phase19"
RNG = 42


def circular_label(X: pd.DataFrame, k: int = 5, classes: int = 3) -> pd.Series:
    """Build the leak a researcher builds by accident: z-score a few of the
    model's own features, sum them, bin the sum. Deterministic in X."""
    rng = np.random.default_rng(RNG)
    cols = list(rng.choice(X.columns, size=min(k, X.shape[1]), replace=False))
    z = (X[cols] - X[cols].mean()) / X[cols].std().replace(0, 1)
    s = z.sum(axis=1).fillna(0.0)
    y = tertiles(s, labels=tuple(f"C{i}" for i in range(classes)))
    return y, cols


def datasets() -> dict:
    """Ten public benchmarks, chosen to span the axes the detector might care
    about: sample size (150 to 5,000), dimensionality (4 to 4,096), and
    feature density (dense assays vs sparse pixels and bag-of-words). The
    sparse high-dimensional entries are deliberate -- that is where the first
    round failed, and a validation suite that avoids its known weak spot is
    not a validation suite."""
    out = {}

    d = load_iris(as_frame=True)
    out["iris"] = (d.data, d.target.astype(str), "botany, n=150, p=4")

    d = load_wine(as_frame=True)
    out["wine"] = (d.data, d.target.astype(str), "chemical assay, n=178, p=13")

    d = load_breast_cancer(as_frame=True)
    out["breast_cancer"] = (d.data, d.target.astype(str),
                            "medical diagnostics, n=569, p=30")

    d = load_diabetes(as_frame=True)
    y = pd.qcut(d.target, 3, labels=["lo", "mid", "hi"]).astype(str)
    out["diabetes"] = (d.data, pd.Series(y), "clinical, n=442, p=10, binned")

    d = load_digits(as_frame=True)
    X = d.data.loc[:, d.data.std() > 0]
    out["digits"] = (X, d.target.astype(str),
                     "digit pixels, n=1797, p=61, sparse")

    d = fetch_california_housing(as_frame=True)
    X = d.data.sample(n=3000, random_state=RNG)
    y = pd.qcut(d.target.loc[X.index], 3, labels=["lo", "mid", "hi"]).astype(str)
    out["california_housing"] = (X.reset_index(drop=True),
                                 pd.Series(y).reset_index(drop=True),
                                 "census demography, n=3000, p=8")

    try:
        d = fetch_covtype()
        idx = np.random.default_rng(RNG).choice(len(d.data), 5000, replace=False)
        X = pd.DataFrame(d.data[idx], columns=[f"c{i}" for i in range(d.data.shape[1])])
        out["covtype"] = (X, pd.Series(d.target[idx]).astype(str),
                          "forest cover, n=5000, p=54")
    except Exception as exc:                                   # noqa: BLE001
        print(f"  (covtype unavailable: {type(exc).__name__})")

    try:
        d = fetch_olivetti_faces()
        X = pd.DataFrame(d.data, columns=[f"px{i}" for i in range(d.data.shape[1])])
        X = X.loc[:, X.std() > 0]
        out["olivetti_faces"] = (X, pd.Series(d.target).astype(str),
                                 f"face pixels, n=400, p={X.shape[1]}, sparse")
    except Exception as exc:                                   # noqa: BLE001
        print(f"  (olivetti unavailable: {type(exc).__name__})")

    try:
        d = fetch_20newsgroups_vectorized(subset="train")
        rng = np.random.default_rng(RNG)
        ridx = rng.choice(d.data.shape[0], 2000, replace=False)
        sub = d.data[ridx]
        keep = np.asarray((sub > 0).sum(axis=0)).ravel()
        cidx = np.argsort(-keep)[:300]
        X = pd.DataFrame(sub[:, cidx].toarray(),
                         columns=[f"t{i}" for i in range(len(cidx))])
        out["20newsgroups"] = (X, pd.Series(d.target[ridx]).astype(str),
                               "bag-of-words, n=2000, p=300, very sparse")
    except Exception as exc:                                   # noqa: BLE001
        print(f"  (20newsgroups unavailable: {type(exc).__name__})")

    Xs, ys = make_classification(n_samples=2000, n_features=30, n_informative=10,
                                 n_redundant=5, n_classes=3, random_state=RNG)
    out["synthetic_control"] = (pd.DataFrame(Xs, columns=[f"f{i}" for i in range(30)]),
                                pd.Series(ys).astype(str),
                                "synthetic, honest by construction")
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    print("Testing the detector on benchmarks with no connection to this corpus.")
    print(f"thresholds: warn > {SPREAD_WARN}, fail > {SPREAD_FAIL}\n")

    for name, (X, y_honest, note) in datasets().items():
        X = X.reset_index(drop=True)
        y_honest = pd.Series(y_honest).reset_index(drop=True)
        y_circ, cols = circular_label(X)
        if y_circ is None:
            print(f"{name}: circular label not constructible (too sparse); "
                  f"skipping\n")
            continue
        y_circ = y_circ.reset_index(drop=True)

        honest = LeakGuard(X, y_honest, seeds=(42,)).model_family_spread()
        leaky = LeakGuard(X, y_circ, seeds=(42,)).model_family_spread()
        h, l = honest.results[0], leaky.results[0]
        hs = h.numbers["spread_linear_minus_flexible"]
        ls = l.numbers["spread_linear_minus_flexible"]
        ok = h.verdict in ("pass", "warn") and l.verdict == "fail"

        # self-calibrated variant: anchor to a circular label built on this X
        ch = LeakGuard(X, y_honest, seeds=(42,)).calibrated_spread().results[0]
        cl = LeakGuard(X, y_circ, seeds=(42,)).calibrated_spread().results[0]
        chr_ = ch.numbers.get("ratio", float("nan"))
        clr = cl.numbers.get("ratio", float("nan"))
        cal_ok = (cl.verdict == "fail") and (ch.verdict == "pass")

        print(f"{name}  ({note})")
        print(f"   circular label built from: {cols}")
        print(f"   honest   spread {hs:+.4f}  -> {h.verdict.upper()}")
        print(f"   circular spread {ls:+.4f}  -> {l.verdict.upper()}")
        print(f"   fixed-threshold: separation {ls - hs:+.4f}  "
              f"{'DETECTED' if ok else 'MISSED'}")
        print(f"   self-calibrated: honest ratio {chr_:+.2f} ({ch.verdict}), "
              f"circular ratio {clr:+.2f} ({cl.verdict})  "
              f"{'DETECTED' if cal_ok else 'MISSED'}\n")

        rows.append({"dataset": name, "note": note,
                     "n": int(len(X)), "n_features": int(X.shape[1]),
                     "honest_spread": round(hs, 4), "honest_verdict": h.verdict,
                     "circular_spread": round(ls, 4), "circular_verdict": l.verdict,
                     "separation": round(ls - hs, 4), "detected": bool(ok),
                     "cal_honest_ratio": round(float(chr_), 4),
                     "cal_circular_ratio": round(float(clr), 4),
                     "cal_honest_verdict": ch.verdict,
                     "cal_circular_verdict": cl.verdict,
                     "cal_detected": bool(cal_ok)})

    n_ok = sum(r["detected"] for r in rows)
    n_cal = sum(r["cal_detected"] for r in rows)
    print("=" * 64)
    print(f"fixed threshold  : {n_ok}/{len(rows)} external benchmarks")
    print(f"self-calibrated  : {n_cal}/{len(rows)} external benchmarks")
    seps = [r["separation"] for r in rows]
    print(f"separation: min {min(seps):+.4f}  median "
          f"{float(np.median(seps)):+.4f}  max {max(seps):+.4f}")

    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "thresholds": {"warn": SPREAD_WARN, "fail": SPREAD_FAIL},
               "n_datasets": len(rows), "n_detected_fixed": n_ok,
               "n_detected_calibrated": n_cal, "results": rows}
    (OUT / "leakguard_external.json").write_text(json.dumps(payload, indent=2))
    pd.DataFrame(rows).to_csv(OUT / "leakguard_external.csv", index=False)
    print(f"\nwrote {(OUT / 'leakguard_external.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
