#!/usr/bin/env python3
"""Phase 71: CPU time of one run of the default screen on each decidable entry.

Phase 64 recorded wall-clock time, which counts any time the machine slept.
This times one run (three models, four labels, five folds) per entry with the
process CPU clock on a single thread.

Run:  OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1 python scripts/phase71_runtime.py
Writes outputs/phase71/runtime.json
"""
import json
import pathlib
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def one(name):
    from leakguard import LeakGuard
    from phase64_anchor_variance import load
    X, y = load(name)
    X, y = X.reset_index(drop=True), pd.Series(y).reset_index(drop=True)
    t = time.process_time()
    LeakGuard(X, y, seeds=(42,)).calibrated_spread()
    return {"dataset": name, "n": len(X), "p": X.shape[1],
            "classes": int(y.nunique()), "cpu_seconds": round(time.process_time() - t, 1)}


def main() -> int:
    names = json.loads((ROOT / "outputs/phase70/suite_summary.json").read_text())["decidable"]
    with Pool(8) as pool:
        rows = list(pool.imap_unordered(one, names))
    rows.sort(key=lambda r: -r["cpu_seconds"])
    s = [r["cpu_seconds"] for r in rows]
    out = {"median": round(float(np.median(s)), 1), "p90": round(float(np.percentile(s, 90)), 1),
           "max": max(s), "slowest": rows[0]["dataset"], "rows": rows}
    (ROOT / "outputs/phase71").mkdir(exist_ok=True)
    (ROOT / "outputs/phase71/runtime.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "rows"}, rows[:5])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
