#!/usr/bin/env python3
"""Phase 30: the audit against a wide benchmark suite.

Ten datasets is a thin basis for any claim about transfer, and the paper says
so about other people's evidence. This widens the suite to roughly two dozen
public benchmarks drawn from OpenML and scikit-learn, spanning tabular census
and credit data, physical measurements, images, text, and audio-derived
features, with n from 150 to 20,000 and p from 4 to 4,096.

Protocol is unchanged and deliberately unfavourable:

  thresholds are frozen   Every cut-off is the one committed in leakguard.py
                          before this suite existed. Tuning them here would
                          fit the transfer test itself.

  false positives count   Detection requires firing on the circular label AND
                          staying silent on the honest one, on the same data.
                          A check that fires on everything scores zero.

  inconclusive is not a   Where a known-circular anchor cannot move the model
  detection               families at all, the check refuses to answer. Those
                          are reported separately rather than counted either
                          way, because "no resolution" and "looks clean" are
                          different statements.

Run:  python scripts/phase30_wide_audit.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, make_classification

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard, tertiles                      # noqa: E402
from phase19_leakguard_external import circular_label, datasets as base_sets  # noqa: E402

OUT = ROOT / "outputs" / "phase30"
SEED = 42
MAX_N = 2500            # cap rows so the greedy search stays affordable
MAX_P = 400             # cap columns likewise; wider sets are kept from base

# name -> OpenML identifier. Chosen for variety of domain and shape, not for
# how well the detector is expected to do on them.
OPENML = [
    ("adult", 1590), ("credit-g", 31), ("spambase", 44),
    ("phoneme", 1489), ("vehicle", 54), ("segment", 40984),
    ("satimage", 182), ("optdigits", 28), ("mfeat-fourier", 14),
    ("wine-quality-white", 40498), ("electricity", 151),
    ("banknote", 1462), ("kc1", 1067), ("pc3", 1050),
    ("ilpd", 1480), ("blood-transfusion", 1464),
]


def load_openml(name: str, did: int):
    d = fetch_openml(data_id=did, as_frame=True, parser="auto")
    X = d.data.select_dtypes(include=[np.number]).copy()
    y = pd.Series(d.target).astype(str)
    keep = X.notna().all(axis=1) & y.notna()
    X, y = X[keep], y[keep]
    X = X.loc[:, X.std() > 0]
    if X.shape[1] < 4 or len(X) < 120 or y.nunique() < 2:
        raise ValueError("unusable after cleaning")
    if len(X) > MAX_N:
        idx = np.random.default_rng(SEED).choice(len(X), MAX_N, replace=False)
        X, y = X.iloc[idx], y.iloc[idx]
    if X.shape[1] > MAX_P:
        X = X.iloc[:, :MAX_P]
    return X.reset_index(drop=True), y.reset_index(drop=True)


def all_datasets(quick: bool):
    out = {}
    for name, (X, y, note) in base_sets().items():
        out[name] = (X.reset_index(drop=True),
                     pd.Series(y).reset_index(drop=True), note)
    if quick:
        return out
    for name, did in OPENML:
        try:
            X, y = load_openml(name, did)
            out[name] = (X, y, f"OpenML {did}, n={len(X)}, p={X.shape[1]}")
            print(f"  loaded {name}: n={len(X)} p={X.shape[1]}", flush=True)
        except Exception as exc:                                # noqa: BLE001
            print(f"  skipped {name}: {type(exc).__name__}", flush=True)
    return out


def verdict(res, name):
    for r in res:
        if r.name == name:
            return r.verdict
    return "absent"


def run(X, y, pool):
    """The knowledge-free screen as it now ships.

    subset_reconstruction was withdrawn from the library: it fired on honest
    labels in every benchmark it was tried on, and a check that cannot stay
    quiet on clean data is worse than no check. What remains is the raw
    family spread and its self-calibrated form.
    """
    lg = LeakGuard(X, y, seeds=(SEED,))
    lg.model_family_spread()
    lg.calibrated_spread()
    return verdict(lg.results, "model_family_spread"), \
        verdict(lg.results, "calibrated_spread")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--pool", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    print("loading benchmarks:")
    ds = all_datasets(args.quick)
    print(f"\n{len(ds)} benchmarks\n")
    print(f"{'dataset':<22}{'n':>6}{'p':>6}  {'raw c/h':>14}{'calib c/h':>14}  {'audit':>8}")
    print("-" * 76)

    rows = []
    for name, (X, y_h, note) in ds.items():
        y_c, cols = circular_label(X)
        if y_c is None:
            print(f"{name:<22}  circular label not constructible; skipped")
            continue
        y_c = y_c.reset_index(drop=True)
        try:
            sc, pc = run(X, y_c, args.pool)
            sh, ph = run(X, y_h, args.pool)
        except Exception as exc:                                # noqa: BLE001
            print(f"{name:<22}  FAILED {type(exc).__name__}")
            continue

        sub_ok = sc == "fail" and sh == "pass"
        spr_ok = pc == "fail" and ph == "pass"
        incon = "inconclusive" in (pc, ph)
        audit = sub_ok or spr_ok
        rows.append({"dataset": name, "n": int(len(X)), "p": int(X.shape[1]),
                     "raw_spread_circ": sc, "raw_spread_honest": sh,
                     "spread_circ": pc, "spread_honest": ph,
                     "raw_spread_detects": bool(sub_ok),
                     "spread_detects": bool(spr_ok),
                     "inconclusive": bool(incon),
                     "audit_detects": bool(audit)})
        print(f"{name:<22}{len(X):>6}{X.shape[1]:>6}  {sc+'/'+sh:>14}"
              f"{pc+'/'+ph:>14}  {('DETECT' if audit else 'miss'):>8}", flush=True)

    n = len(rows)
    dec = [r for r in rows if not r["inconclusive"]]
    a = sum(r["audit_detects"] for r in rows)
    s = sum(r["raw_spread_detects"] for r in rows)
    p = sum(r["spread_detects"] for r in rows)
    ad = sum(r["audit_detects"] for r in dec)

    print("\n" + "=" * 76)
    print(f"  benchmarks tested          : {n}")
    print(f"  family-spread alone        : {p}/{n}")
    print(f"  raw fixed threshold alone  : {s}/{n}")
    print(f"  FULL AUDIT (either fires)  : {a}/{n}  ({100*a/max(1,n):.0f}%)")
    print(f"  excluding inconclusive     : {ad}/{len(dec)} "
          f"({100*ad/max(1,len(dec)):.0f}%)")
    print(f"\n  only raw threshold : {[r['dataset'] for r in rows if r['raw_spread_detects'] and not r['spread_detects']]}")
    print(f"  only calibrated    : {[r['dataset'] for r in rows if r['spread_detects'] and not r['raw_spread_detects']]}")
    print(f"  missed by both     : {[r['dataset'] for r in rows if not r['audit_detects']]}")
    print(f"  inconclusive       : {[r['dataset'] for r in rows if r['inconclusive']]}")

    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "n_benchmarks": n, "spread_alone": p, "subset_alone": s,
               "full_audit": a, "decidable": len(dec), "audit_on_decidable": ad,
               "thresholds": "frozen; identical to leakguard.py",
               "rows": rows}
    (OUT / "wide_audit.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {(OUT / 'wide_audit.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
