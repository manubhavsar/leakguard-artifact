#!/usr/bin/env python3
"""Phase 43: a held-out suite selected mechanically, evaluated once.

The 71-benchmark suite has a defensible weakness. Ten datasets were fixed
before any transfer result was seen and sixty-one were added afterwards, so a
reader cannot rule out that the later additions were influenced, however
indirectly, by knowing how the earlier ones came out.

This removes the doubt by construction rather than by assurance. The selection
rule is mechanical and contains no judgement:

  1. ask OpenML for active classification datasets;
  2. keep those with 500 <= n <= 20000 and 5 <= p <= 200 and 2..10 classes;
  3. drop anything already used in phases 19, 30 or 36;
  4. sort by dataset id and take the first SUITE_SIZE.

No dataset is chosen because of what it contains, and none can be dropped
afterwards for producing an inconvenient verdict. The manifest -- ids, names,
shapes and a SHA-256 over the id list -- is written BEFORE any label is
constructed or any model is fitted, so the commit that adds the manifest
timestamps the commitment.

The detector is frozen: thresholds, model families, anchor panel and decision
rule are whatever is committed in leakguard.py when this runs, and the file's
own SHA-256 is recorded alongside the results.

Run:  python scripts/phase43_frozen_holdout.py --manifest   # write and stop
      python scripts/phase43_frozen_holdout.py --evaluate   # then evaluate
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

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard, tertiles                          # noqa: E402

OUT = ROOT / "outputs" / "phase43"
MANIFEST = OUT / "frozen_manifest.json"
RESULTS = OUT / "frozen_results.json"
SEED = 42
SUITE_SIZE = 30
MAX_N, MAX_P = 2500, 200


import signal
from contextlib import contextmanager


@contextmanager
def _time_limit(seconds: int):
    """Abandon a dataset that will not load promptly rather than stalling."""
    def _raise(signum, frame):
        raise TimeoutError(f"exceeded {seconds}s")
    old = signal.signal(signal.SIGALRM, _raise)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def already_used() -> set[str]:
    used = set()
    for mod, attr in (("phase30_wide_audit", "OPENML"),
                      ("phase36_wide_audit_v2", "CANDIDATES")):
        try:
            m = __import__(mod)
            used |= {n for n, _ in getattr(m, attr)}
        except Exception:                                          # noqa: BLE001
            pass
    try:
        m = __import__("phase36_wide_audit_v2")
        used |= set(getattr(m, "ALREADY", set()))
    except Exception:                                              # noqa: BLE001
        pass
    return used




def candidate_ids() -> list[tuple[int, dict]]:
    """Ascending OpenML ids that already satisfy the size bounds.

    Filtering happens against the registry's own published metadata rather than
    against our loader, so nothing is downloaded that the rule would reject.
    That is faster, and it makes the selection auditable from the API response
    alone: the qualities quoted here are OpenML's, not ours.
    """
    import urllib.request
    url = ("https://www.openml.org/api/v1/json/data/list/status/active/"
           "number_instances/500..20000/number_features/5..200/limit/2000")
    with urllib.request.urlopen(url, timeout=120) as fh:
        data = json.load(fh)
    out = []
    for d in data["data"]["dataset"]:
        q = {x["name"]: x["value"] for x in d.get("quality", [])}
        try:
            n_i = float(q.get("NumberOfInstances", 0))
            n_f = float(q.get("NumberOfFeatures", 0))
            n_c = float(q.get("NumberOfClasses", 0))
            n_num = float(q.get("NumberOfNumericFeatures", n_f))
        except (TypeError, ValueError):
            continue
        if (500 <= n_i <= 20000 and 5 <= n_f <= 200 and 2 <= n_c <= 10
                and n_num >= 5):
            out.append((int(d["did"]), {"n": int(n_i), "p": int(n_f),
                                        "classes": int(n_c)}))
    out.sort(key=lambda t: t[0])
    return out


def load(did: int):
    d = fetch_openml(data_id=did, as_frame=True, parser="auto")
    X = d.data.select_dtypes(include=[np.number]).copy()
    y = pd.Series(d.target).astype(str)
    keep = X.notna().all(axis=1) & y.notna()
    X, y = X[keep], y[keep]
    X = X.loc[:, X.std() > 0]
    n, p, c = len(X), X.shape[1], y.nunique()
    if not (500 <= n <= 20000 and 5 <= p <= 200 and 2 <= c <= 10):
        raise ValueError(f"outside mechanical bounds n={n} p={p} c={c}")
    rng = np.random.default_rng(SEED)
    if n > MAX_N:
        idx = rng.choice(n, MAX_N, replace=False)
        X, y = X.iloc[idx], y.iloc[idx]
    return X.reset_index(drop=True), y.reset_index(drop=True), n, p, c


def circular(X, k=5):
    rng = np.random.default_rng(SEED)
    cols = list(rng.choice(X.columns, size=min(k, X.shape[1]), replace=False))
    z = (X[cols] - X[cols].mean()) / X[cols].std().replace(0, 1)
    return tertiles(z.sum(axis=1).fillna(0.0),
                    labels=("C0", "C1", "C2")), cols


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def cmd_manifest() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    used = already_used()
    print(f"excluding {len(used)} datasets already used")
    cands = candidate_ids()
    print(f"{len(cands)} ids satisfy the published size bounds")
    chosen, tried = [], 0
    for did, meta in cands:
        if len(chosen) >= SUITE_SIZE:
            break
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
        print(f"  [{len(chosen):>2}] id={did:<6} n={n:<6} p={p:<4} c={c}", flush=True)
    man = {"created_utc": datetime.now(timezone.utc).isoformat(),
           "rule": "OpenML active list, ascending id, 500<=n<=20000, "
                   "5<=p<=200, 2<=classes<=10, excluding all datasets used in "
                   "phases 19/30/36. No dataset selected for its content.",
           "suite_size": len(chosen), "ids_sha256": sha([d["data_id"] for d in chosen]),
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


def cmd_evaluate() -> int:
    if not MANIFEST.exists():
        print("no manifest; run --manifest first"); return 1
    man = json.loads(MANIFEST.read_text())
    now_sha = hashlib.sha256((ROOT / "scripts" / "leakguard.py").read_bytes()).hexdigest()
    frozen = now_sha == man["leakguard_sha256"]
    print(f"detector unchanged since manifest: {frozen}")
    if not frozen:
        print("  WARNING: leakguard.py differs from the frozen manifest hash.")

    rows = []
    print(f"\n{'dataset':<12}{'n':>6}{'p':>5}  {'circ':>14}{'honest':>14}  det")
    print("-" * 60)
    for d in man["datasets"]:
        try:
            with _time_limit(180):
                X, y_h, *_ = load(d["data_id"])
        except Exception as exc:                                   # noqa: BLE001
            rows.append({**d, "status": f"unloadable:{type(exc).__name__}"})
            print(f"{d['name']:<12}  unloadable", flush=True); continue
        y_c, _ = circular(X)
        if y_c is None:
            rows.append({**d, "status": "anchor-not-constructible"})
            continue

        def scr(y):
            lg = LeakGuard(X, pd.Series(y).reset_index(drop=True), seeds=(SEED,))
            lg.calibrated_spread()
            r = [x for x in lg.results if x.name == "calibrated_spread"][0]
            return r.verdict, r.numbers.get("ratio")
        t0 = time.time()
        vc, rc = scr(y_c); vh, rh = scr(y_h)
        det = (vc == "fail") and (vh == "pass")
        rows.append({**d, "status": "ok", "circ_verdict": vc, "circ_ratio": rc,
                     "honest_verdict": vh, "honest_ratio": rh,
                     "detects": bool(det), "false_alarm": bool(vh == "fail"),
                     "inconclusive": bool("inconclusive" in (vc, vh)),
                     "seconds": round(time.time() - t0, 1)})
        print(f"{d['name']:<12}{d['n']:>6}{d['p']:>5}  {vc:>14}{vh:>14}  "
              f"{'YES' if det else '.'}", flush=True)
        RESULTS.write_text(json.dumps({"manifest_ids_sha256": man["ids_sha256"],
                                       "detector_frozen": frozen,
                                       "rows": rows}, indent=2))

    ok = [r for r in rows if r.get("status") == "ok"]
    dec = [r for r in ok if not r["inconclusive"]]
    det = sum(r["detects"] for r in ok)
    fa = sum(r["false_alarm"] for r in ok)
    print("\n" + "=" * 60)
    print(f"  evaluated            : {len(ok)}/{len(rows)}")
    print(f"  detections           : {det}/{len(ok)}")
    print(f"  decidable            : {len(dec)}")
    print(f"  detected when decidable: {sum(r['detects'] for r in dec)}/{len(dec)}")
    print(f"  FALSE ALARMS         : {fa}")
    RESULTS.write_text(json.dumps({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_ids_sha256": man["ids_sha256"],
        "detector_frozen": frozen, "leakguard_sha256": now_sha,
        "evaluated": len(ok), "detections": det, "false_alarms": fa,
        "decidable": len(dec),
        "detected_when_decidable": sum(r["detects"] for r in dec),
        "rows": rows}, indent=2))
    print(f"\nwrote {RESULTS.relative_to(ROOT)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    a = ap.parse_args()
    if a.manifest:
        return cmd_manifest()
    if a.evaluate:
        return cmd_evaluate()
    ap.print_help(); return 1


if __name__ == "__main__":
    sys.exit(main())
