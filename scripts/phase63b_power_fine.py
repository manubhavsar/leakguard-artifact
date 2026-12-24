#!/usr/bin/env python3
"""Phase 63b: the power curve between a noise-free composite and R^2 = 0.8.

Phase 63 showed detection falling from every run at sigma = 0 to almost none at
sigma = 0.5 (R^2 = 0.8), with no points in between. This fills that interval at
p = 30, k = 5 and the three sample sizes, so the paper can say where the
default rule stops detecting.

Run:  python scripts/phase63b_power_fine.py [--workers 2] [--reps 6]
Writes outputs/phase63/power_curve_fine.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from datetime import datetime, timezone
from multiprocessing import Pool

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from phase63_power_curve import one                                # noqa: E402

SIGMAS = [0.1, 0.2, 0.3, 0.4]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--reps", type=int, default=6)
    a = ap.parse_args()
    tasks = [(n, 30, 5, s, r) for n in (500, 1000, 2000) for s in SIGMAS for r in range(a.reps)]
    rows = []
    with Pool(a.workers) as pool:
        for row in pool.imap_unordered(one, tasks):
            rows.append(row)
            if len(rows) % 12 == 0:
                print(f"  {len(rows)}/{len(tasks)}", flush=True)
    out = ROOT / "outputs" / "phase63" / "power_curve_fine.json"
    out.write_text(json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(),
                               "sigmas": SIGMAS, "reps": a.reps, "rows": rows}, indent=2))
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
