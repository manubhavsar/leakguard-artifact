"""Phase 54 -- the same six families, scored by the composite statistic.

One objection to a screen of this kind stands above the others:
every leaked label the screen was tested on is a z-scored sum of columns cut
at tertiles, which is the same shape as the anchor the screen calibrates
against. Calibration and test shared a design, so a detection rate measured
that way says little about leaks built any other way.

Phase 50 ran the six families through the default one-sided calibrated ratio
and found it close to blind outside the anchor panel: 0 of 21 on two-column,
quadratic and interaction targets. That is the behaviour the mechanism
predicts, but it is not the whole library. Section 3 ships a composite that
calibrates three components against the same anchor and reports the strongest:
the marginal correlation, the spread, and the spread sign-flipped. The last of
those is what catches ELEC2 when the default passes.

This script repeats phase 50 exactly, on the same committed identifier list and
the same datasets, scoring the composite instead. Two things are measured, and
the second decides whether the first is worth anything: how many of the leaks
the default missed the composite recovers, and how often the composite fires on
the published labels, where the default never did.

  equal        z-sum of k columns, unit weights          (the original; in panel)
  weighted     z-sum with random positive weights        (in panel)
  narrow       k = 2 columns only                        (outside: wrong width)
  quadratic    sum of squared z-scores                    (outside: nonlinear)
  interaction  z1*z2 + z3*z4                              (outside: nonlinear)
  rank         sum of rank-transformed columns            (outside: monotone,
                                                           not linear in X)

The published label is screened once per dataset and reused, so the
false-alarm count is a property of the dataset rather than of the family.

Run:  python scripts/phase54_family_composite.py [--workers 11]
Writes outputs/phase50/family_holdout_composite.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard, tertiles                          # noqa: E402
from phase43_frozen_holdout import load, MANIFEST, SEED            # noqa: E402

OUT = ROOT / "outputs" / "phase54"
K = 5
FAMILIES = ["equal", "weighted", "narrow", "quadratic", "interaction", "rank"]
IN_PANEL = {"equal", "weighted"}


def leak(X: pd.DataFrame, family: str):
    """Build a leaked label of the given family from k columns of X.

    Every family ends in a tertile cut so the task shape is held fixed and the
    only thing that varies is how the columns are combined.
    """
    rng = np.random.default_rng(SEED)
    k = 2 if family == "narrow" else min(K, X.shape[1])
    cols = list(rng.choice(X.columns, size=k, replace=False))
    sub = X[cols]
    z = ((sub - sub.mean()) / sub.std().replace(0, 1)).fillna(0.0)

    if family in ("equal", "narrow"):
        v = z.sum(axis=1)
    elif family == "weighted":
        w = rng.uniform(0.5, 2.0, size=z.shape[1])
        v = z.to_numpy() @ w
    elif family == "quadratic":
        v = (z ** 2).sum(axis=1)
    elif family == "interaction":
        a = z.to_numpy()
        v = a[:, 0] * a[:, 1] + (a[:, 2] * a[:, 3] if a.shape[1] >= 4 else 0.0)
    elif family == "rank":
        v = sub.rank(axis=0).sum(axis=1)
    else:
        raise ValueError(family)

    return tertiles(pd.Series(np.asarray(v, float), index=X.index),
                    labels=("C0", "C1", "C2")), cols


def screen(X, y):
    """The composite screen: strongest of three components, each divided by
    what it yields on a known planted label built on this same X."""
    lg = LeakGuard(X, pd.Series(y).reset_index(drop=True), seeds=(SEED,))
    lg.composite_screen()
    r = [x for x in lg.results if x.name == "composite_screen"][0]
    nums = r.numbers or {}
    return r.verdict, (nums.get("strongest"), nums.get("score"))


def one_dataset(meta: dict) -> dict:
    t0 = time.time()
    try:
        X, y_h, *_ = load(meta["data_id"])
    except Exception as exc:                                       # noqa: BLE001
        return {**meta, "status": f"unloadable:{type(exc).__name__}"}

    vh, rh = screen(X, y_h)                 # once; family-independent
    fams = {}
    for fam in FAMILIES:
        try:
            y_c, cols = leak(X, fam)
            if y_c is None or pd.Series(y_c).nunique() < 2:
                fams[fam] = {"status": "not-constructible"}
                continue
            vc, rc = screen(X, y_c)
            fams[fam] = {"status": "ok", "circ_verdict": vc, "circ_ratio": rc,
                         "detects": bool(vc == "fail" and vh == "pass"),
                         "inconclusive": bool("inconclusive" in (vc, vh)),
                         "k": len(cols)}
        except Exception as exc:                                   # noqa: BLE001
            fams[fam] = {"status": f"error:{type(exc).__name__}"}
    return {**meta, "status": "ok", "honest_verdict": vh, "honest_ratio": rh,
            "false_alarm": bool(vh == "fail"), "families": fams,
            "seconds": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    man = json.loads(MANIFEST.read_text())
    now = hashlib.sha256((ROOT / "scripts" / "leakguard.py").read_bytes()).hexdigest()
    print(f"manifest datasets      : {len(man['datasets'])}")
    print(f"detector hash matches  : {now == man['leakguard_sha256']}")
    print(f"families               : {', '.join(FAMILIES)}")
    print(f"workers                : {args.workers}\n", flush=True)

    with Pool(args.workers) as pool:
        rows = []
        for r in pool.imap_unordered(one_dataset, man["datasets"]):
            rows.append(r)
            tag = r.get("status", "?")
            if tag == "ok":
                hits = "".join("Y" if r["families"].get(f, {}).get("detects")
                               else "." for f in FAMILIES)
                print(f"  {r['name'][:22]:24s}{hits}  honest={r['honest_verdict']}"
                      f"  {r['seconds']}s", flush=True)
            else:
                print(f"  {r['name'][:22]:24s}{tag}", flush=True)

    ok = [r for r in rows if r.get("status") == "ok"]
    summary = {}
    for fam in FAMILIES:
        f = [r["families"].get(fam, {}) for r in ok]
        usable = [x for x in f if x.get("status") == "ok"]
        dec = [x for x in usable if not x["inconclusive"]]
        summary[fam] = {
            "in_anchor_panel": fam in IN_PANEL,
            "evaluated": len(usable),
            "detections": sum(x["detects"] for x in usable),
            "decidable": len(dec),
            "detected_when_decidable": sum(x["detects"] for x in dec),
        }
    fa = sum(r["false_alarm"] for r in ok)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_ids_sha256": man["ids_sha256"],
        "detector_frozen": now == man["leakguard_sha256"],
        "leakguard_sha256": now,
        "note": ("Identical to phase 50 -- same datasets, same families, same "
                 "thresholds -- but scored with the composite statistic rather "
                 "than the default one-sided calibrated ratio."),
        "evaluated_datasets": len(ok),
        "false_alarms": fa,
        "by_family": summary,
        "rows": rows,
    }
    (OUT / "family_holdout_composite.json").write_text(json.dumps(report, indent=1))

    print("\n" + "=" * 68)
    print(f"{'family':14s}{'in panel':>10}{'detections':>12}{'decidable':>11}"
          f"{'det/dec':>10}")
    print("-" * 68)
    for fam, v in summary.items():
        print(f"{fam:14s}{str(v['in_anchor_panel']):>10}"
              f"{v['detections']:>7}/{v['evaluated']:<4}{v['decidable']:>11}"
              f"{v['detected_when_decidable']:>7}/{v['decidable']:<3}")
    print("-" * 68)
    print(f"false alarms on published labels: {fa}/{len(ok)}")
    print(f"\nwrote {OUT / 'family_holdout_composite.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
