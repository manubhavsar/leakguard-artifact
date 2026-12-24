#!/usr/bin/env python3
"""Phase 58: a second sealed tranche, because the first is spent.

A reviewer can make a sharp objection to phase 54. The composite statistic
contains the sign-flipped component, and the thirty datasets of phase 43 are
what told us to ship that component disabled as a default. Nothing about the
composite was re-fitted on those thirty -- its thresholds and anchor panel are
the ones committed long before -- but the suite did inform a design decision
about one of its parts, so running the composite there is not a prediction made
in ignorance of the data. The honest word for phase 54 is a re-scoring, not a
held-out test.

This builds the held-out test the composite never had. The selection rule is
the one phase 43 committed, continued:

  1. ask OpenML for active classification datasets;
  2. keep 500 <= n <= 20000, 5 <= p <= 200, 2..10 classes;
  3. drop everything used in phases 19, 30, 36 AND in the phase 43 manifest;
  4. sort by dataset id and take the next thirty.

Both rules are scored on it, over the same six leak families, with the
thresholds untouched. The manifest -- ids, shapes, a SHA-256 over the id list
and the detector's own hash -- is written before any label is built.

Run:  python scripts/phase58_second_sealed_tranche.py --manifest
      python scripts/phase58_second_sealed_tranche.py --evaluate [--workers 10]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
import warnings
from datetime import datetime, timezone
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard                                    # noqa: E402
from phase43_frozen_holdout import (                               # noqa: E402
    load, candidate_ids, already_used, _time_limit, SEED,
    MANIFEST as FIRST_MANIFEST)
from phase50_family_holdout import leak, FAMILIES, IN_PANEL        # noqa: E402

OUT = ROOT / "outputs" / "phase58"
MANIFEST = OUT / "second_manifest.json"
RESULTS = OUT / "second_results.json"
SUITE_SIZE = 30


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def cmd_manifest() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    used = already_used()
    first = json.loads(FIRST_MANIFEST.read_text())
    used_ids = {d["data_id"] for d in first["datasets"]}
    print(f"excluding {len(used)} names and {len(used_ids)} ids already spent")

    chosen, tried = [], 0
    for did, _meta in candidate_ids():
        if len(chosen) >= SUITE_SIZE:
            break
        if did in used_ids:
            continue
        tried += 1
        try:
            with _time_limit(180):
                X, y, n, p, c = load(did)
        except Exception:                                          # noqa: BLE001
            continue
        name = f"oml_{did}"
        if name in used:
            continue
        chosen.append({"data_id": did, "name": name, "n": int(n),
                       "p": int(p), "n_classes": int(c)})
        print(f"  [{len(chosen):>2}] id={did:<6} n={n:<6} p={p:<4} c={c}",
              flush=True)

    man = {"created_utc": datetime.now(timezone.utc).isoformat(),
           "rule": "The phase 43 rule, continued: OpenML active list, "
                   "ascending id, 500<=n<=20000, 5<=p<=200, 2<=classes<=10, "
                   "excluding every dataset used in phases 19/30/36 and every "
                   "id in the phase 43 manifest. No dataset selected for its "
                   "content.",
           "supersedes_manifest_sha256": first["ids_sha256"],
           "suite_size": len(chosen),
           "ids_sha256": sha([d["data_id"] for d in chosen]),
           "leakguard_sha256": hashlib.sha256(
               (ROOT / "scripts" / "leakguard.py").read_bytes()).hexdigest(),
           "datasets": chosen}
    MANIFEST.write_text(json.dumps(man, indent=2))
    print(f"\n  tried {tried} ids, selected {len(chosen)}")
    print(f"  ids sha256      : {man['ids_sha256'][:16]}...")
    print(f"  leakguard sha256: {man['leakguard_sha256'][:16]}...")
    print(f"\nwrote {MANIFEST.relative_to(ROOT)}")
    print("COMMIT THIS MANIFEST BEFORE RUNNING --evaluate")
    return 0


def _default(X, y):
    lg = LeakGuard(X, pd.Series(y).reset_index(drop=True), seeds=(SEED,))
    lg.calibrated_spread()
    r = [x for x in lg.results if x.name == "calibrated_spread"][0]
    return r.verdict, r.numbers.get("ratio")


def _composite(X, y):
    lg = LeakGuard(X, pd.Series(y).reset_index(drop=True), seeds=(SEED,))
    lg.composite_screen()
    r = {x.name: x for x in lg.results}.get("composite_screen")
    if r is None:
        return "unavailable", None
    nums = r.numbers or {}
    return r.verdict, (nums.get("strongest"), nums.get("score"))


def one_dataset(meta: dict) -> dict:
    t0 = time.time()
    try:
        X, y_h, *_ = load(meta["data_id"])
    except Exception as exc:                                       # noqa: BLE001
        return {**meta, "status": f"unloadable:{type(exc).__name__}"}

    pub = {}
    for rule, fn in (("default", _default), ("composite", _composite)):
        v, extra = fn(X, y_h)
        pub[rule] = {"verdict": v, "detail": extra}

    fams = {}
    for fam in FAMILIES:
        entry = {"in_panel": fam in IN_PANEL}
        try:
            y_c, cols = leak(X, fam)
            if y_c is None or pd.Series(y_c).nunique() < 2:
                fams[fam] = {**entry, "status": "not-constructible"}
                continue
            entry["k"] = len(cols)
            for rule, fn in (("default", _default), ("composite", _composite)):
                v, extra = fn(X, y_c)
                pv = pub[rule]["verdict"]
                entry[rule] = {
                    "circ_verdict": v, "detail": extra,
                    # a pair counts only when the planted label fails and the
                    # published one passes outright: warn disqualifies either
                    "detects": bool(v == "fail" and pv == "pass"),
                    "inconclusive": bool("inconclusive" in (v, pv)),
                }
            entry["status"] = "ok"
            fams[fam] = entry
        except Exception as exc:                                   # noqa: BLE001
            fams[fam] = {**entry, "status": f"error:{type(exc).__name__}"}

    return {**meta, "status": "ok", "published": pub, "families": fams,
            "seconds": round(time.time() - t0, 1)}


def cmd_evaluate(workers: int) -> int:
    man = json.loads(MANIFEST.read_text())
    now = hashlib.sha256((ROOT / "scripts" / "leakguard.py").read_bytes()).hexdigest()
    frozen = now == man["leakguard_sha256"]
    print(f"datasets: {len(man['datasets'])}  detector unchanged: {frozen}")

    rows = []
    with Pool(workers) as pool:
        for row in pool.imap_unordered(one_dataset, man["datasets"]):
            rows.append(row)
            if row.get("status") == "ok":
                marks = "".join(
                    "D" if row["families"][f].get("default", {}).get("detects")
                    else ("c" if row["families"][f].get("composite", {}).get("detects")
                          else ".")
                    for f in FAMILIES)
                print(f"  {row['name']:<12} {marks}  "
                      f"pub d={row['published']['default']['verdict']:<12} "
                      f"c={row['published']['composite']['verdict']:<6} "
                      f"{row['seconds']}s", flush=True)
            else:
                print(f"  {row['name']:<12} {row['status']}", flush=True)
            RESULTS.write_text(json.dumps({"rows": rows}, indent=2))

    ok = [r for r in rows if r.get("status") == "ok"]
    summary = {}
    for rule in ("default", "composite"):
        by_fam = {}
        for fam in FAMILIES:
            det = dec = 0
            for r in ok:
                f = r["families"].get(fam, {})
                if f.get("status") != "ok" or rule not in f:
                    continue
                if f[rule]["inconclusive"]:
                    continue
                dec += 1
                det += bool(f[rule]["detects"])
            by_fam[fam] = {"in_panel": fam in IN_PANEL,
                           "detected": det, "decidable": dec}
        fa = sum(1 for r in ok if r["published"][rule]["verdict"] == "fail")
        wn = sum(1 for r in ok if r["published"][rule]["verdict"] == "warn")
        summary[rule] = {"by_family": by_fam, "false_fails": fa, "warns": wn,
                         "evaluated": len(ok)}

    print("\n" + "=" * 66)
    print(f"{'family':<13}{'panel':>7}{'default':>14}{'composite':>14}")
    print("-" * 66)
    for fam in FAMILIES:
        a = summary["default"]["by_family"][fam]
        b = summary["composite"]["by_family"][fam]
        print(f"{fam:<13}{'yes' if a['in_panel'] else 'no':>7}"
              f"{a['detected']:>8}/{a['decidable']:<5}"
              f"{b['detected']:>8}/{b['decidable']:<5}")
    print("-" * 66)
    print(f"{'false fails':<13}{'':>7}"
          f"{summary['default']['false_fails']:>8}/{len(ok):<5}"
          f"{summary['composite']['false_fails']:>8}/{len(ok):<5}")
    print(f"{'warns':<13}{'':>7}"
          f"{summary['default']['warns']:>8}/{len(ok):<5}"
          f"{summary['composite']['warns']:>8}/{len(ok):<5}")

    RESULTS.write_text(json.dumps({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_ids_sha256": man["ids_sha256"],
        "detector_frozen": frozen, "leakguard_sha256": now,
        "summary": summary, "rows": rows}, indent=2))
    print(f"\nwrote {RESULTS.relative_to(ROOT)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    if a.manifest:
        return cmd_manifest()
    if a.evaluate:
        return cmd_evaluate(a.workers)
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
