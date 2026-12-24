#!/usr/bin/env python3
"""Run the screen on your own dataset.

    python artifact/run_screen.py --csv data.csv --target label
    python artifact/run_screen.py --openml 31

Prints a verdict, the strongest signature, the columns most likely to be
carrying the leak, and what removing them would cost. Nothing is written and
nothing is modified.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard                                    # noqa: E402

BANNER = """
  LeakGuard -- a screen for targets built from their own features.

  It reports whether a label behaves like one constructed from the feature
  matrix it is paired with. It cannot tell you that a dataset IS leaky: no
  procedure seeing only X and y can separate a label built FROM the features
  from a real outcome that genuinely DEPENDS ON them. Read a FAIL as grounds
  to go and read the label's construction, not as proof.
"""


def load_csv(path, target):
    d = pd.read_csv(path)
    if target not in d.columns:
        raise SystemExit(f"no column {target!r}; have {list(d.columns)[:12]}")
    y = d[target].astype(str)
    X = d.drop(columns=[target]).select_dtypes(include=[np.number])
    X = X.loc[:, X.std() > 0]
    keep = X.notna().all(axis=1) & y.notna()
    return X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)


def load_openml(did):
    from sklearn.datasets import fetch_openml
    d = fetch_openml(data_id=did, as_frame=True, parser="auto")
    X = d.data.select_dtypes(include=[np.number])
    y = pd.Series(d.target).astype(str)
    keep = X.notna().all(axis=1) & y.notna()
    X = X[keep].loc[:, X[keep].std() > 0]
    return X.reset_index(drop=True), y[keep].reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv"); ap.add_argument("--target", default="target")
    ap.add_argument("--openml", type=int)
    ap.add_argument("--group", default=None,
                    help="column identifying repeated units, kept within folds")
    a = ap.parse_args()
    print(BANNER)

    if a.openml:
        X, y = load_openml(a.openml)
    elif a.csv:
        X, y = load_csv(a.csv, a.target)
    else:
        ap.print_help(); return 1

    groups = None
    if a.group and a.csv:
        groups = pd.read_csv(a.csv)[a.group]
    print(f"  {len(X)} rows, {X.shape[1]} numeric features, "
          f"{y.nunique()} classes\n")

    lg = LeakGuard(X, y, groups=groups)
    lg.audit()
    for r in lg.results:
        mark = {"fail": "FAIL", "warn": "WARN", "pass": "pass",
                "inconclusive": "----", "skipped": "skip"}.get(r.verdict, "?")
        print(f"  [{mark}] {r.name}")
        print(f"         {r.detail}\n")

    worst = max((r for r in lg.results),
                key=lambda r: {"fail": 3, "warn": 2}.get(r.verdict, 0))
    if worst.verdict in ("fail", "warn"):
        print("  Localising the responsible columns:\n")
        lg.localize_leak()
        loc = [r for r in lg.results if r.name == "localize_leak"][0]
        for c in loc.numbers["suspects"]:
            print(f"    {c}")
        lg.remove_leak()
        rem = [r for r in lg.results if r.name == "remove_leak"][0]
        print(f"\n  {rem.detail}\n")
        print("  Next step is to read how the label was built, and to check")
        print("  whether those columns could have entered its construction.")
    else:
        print("  No signature found. This is not a certificate: the screen is")
        print("  blind to leaks over one or two columns, and returns nothing")
        print("  when the feature geometry cannot support the test.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
