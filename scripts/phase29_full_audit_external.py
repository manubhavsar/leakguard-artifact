#!/usr/bin/env python3
"""Phase 29: run the whole knowledge-free audit on the external benchmarks.

Phase 19 tested one detector -- model-family spread -- and got 6/10. That
number is a property of a single check, not of the audit, and the check's
blind spot is known and measured: it is silent when the leak spans three or
fewer features, because a low-dimensional composite is as easy for trees as
for a linear model (phase 20b).

subset_reconstruction covers exactly that region on a different principle: if
the target IS a few columns, a few columns reproduce it. Running both is what
the library actually does via audit(), and is what a practitioner would run on
a benchmark they did not build.

Two rules this obeys, both of which cost coverage:

  no threshold tuning   Every cut-off is the one already committed in
                        leakguard.py. Adjusting them until the score improved
                        would be fitting to the very benchmarks used to
                        measure transfer.

  false positives count A check that fires on an honest label is worse than
                        no check. Detection requires firing on the circular
                        label AND staying quiet on the honest one, on the same
                        data.

Run:  python scripts/phase29_full_audit_external.py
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
from leakguard import LeakGuard, tertiles                      # noqa: E402
from phase19_leakguard_external import circular_label, datasets  # noqa: E402

OUT = ROOT / "outputs" / "phase29"
SEED = 42
POOL = 12           # candidate columns for greedy search; keeps runtime sane


def fires(res, name: str) -> bool:
    for r in res:
        if r.name == name:
            return r.verdict in ("fail", "warn")
    return False


def verdict_of(res, name: str) -> str:
    for r in res:
        if r.name == name:
            return r.verdict
    return "absent"


def run(X, y) -> dict:
    lg = LeakGuard(X, y, seeds=(SEED,))
    lg.subset_reconstruction(max_k=3, pool=POOL)
    lg.model_family_spread()
    lg.calibrated_spread()
    return {"results": lg.results,
            "subset": verdict_of(lg.results, "subset_reconstruction"),
            "spread": verdict_of(lg.results, "calibrated_spread")}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"{'dataset':<20}{'subset':>18}{'spread':>18}{'audit':>10}")
    print("-" * 68)
    for name, (X, y_honest, note) in datasets().items():
        X = X.reset_index(drop=True)
        y_honest = pd.Series(y_honest).reset_index(drop=True)
        y_circ, cols = circular_label(X)
        if y_circ is None:
            print(f"{name:<20}  circular label not constructible; skipped")
            continue
        y_circ = y_circ.reset_index(drop=True)

        c = run(X, y_circ)
        h = run(X, y_honest)

        # a check "detects" only if it fires on circular and is quiet on honest
        sub_ok = (c["subset"] in ("fail", "warn")) and (h["subset"] == "pass")
        spr_ok = (c["spread"] == "fail") and (h["spread"] == "pass")
        audit_ok = sub_ok or spr_ok

        rows.append({"dataset": name, "n": int(len(X)),
                     "p": int(X.shape[1]), "planted": cols,
                     "subset_circular": c["subset"], "subset_honest": h["subset"],
                     "spread_circular": c["spread"], "spread_honest": h["spread"],
                     "subset_detects": bool(sub_ok),
                     "spread_detects": bool(spr_ok),
                     "audit_detects": bool(audit_ok)})
        print(f"{name:<20}{c['subset']+'/'+h['subset']:>18}"
              f"{c['spread']+'/'+h['spread']:>18}"
              f"{('DETECT' if audit_ok else 'miss'):>10}", flush=True)

    n = len(rows)
    a = sum(r["audit_detects"] for r in rows)
    s_only = [r["dataset"] for r in rows if r["subset_detects"] and not r["spread_detects"]]
    p_only = [r["dataset"] for r in rows if r["spread_detects"] and not r["subset_detects"]]
    miss = [r["dataset"] for r in rows if not r["audit_detects"]]

    print("\n" + "=" * 68)
    print(f"  spread alone : {sum(r['spread_detects'] for r in rows)}/{n}")
    print(f"  subset alone : {sum(r['subset_detects'] for r in rows)}/{n}")
    print(f"  FULL AUDIT   : {a}/{n}")
    print(f"\n  caught only by subset_reconstruction: {s_only}")
    print(f"  caught only by family spread:         {p_only}")
    print(f"  missed by both:                       {miss}")

    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "n_datasets": n,
               "spread_only": sum(r["spread_detects"] for r in rows),
               "subset_only": sum(r["subset_detects"] for r in rows),
               "full_audit": a,
               "subset_exclusive": s_only, "spread_exclusive": p_only,
               "missed": miss,
               "note": "thresholds unchanged from leakguard.py; detection "
                       "requires firing on circular AND passing on honest",
               "rows": rows}
    (OUT / "full_audit_external.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {(OUT / 'full_audit_external.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
