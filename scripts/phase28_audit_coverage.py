#!/usr/bin/env python3
"""Phase 28: what fraction of the leak space does the audit actually cover?

The honest weakness of a single detector is that it has a blind spot and no
way to know it. Phase 20b measured ours precisely: model_family_spread fires
from k=4 features upward and is silent at k<=3, because a two- or
three-feature composite is low-dimensional enough that trees fit it as well
as a linear model does.

subset_reconstruction was added to cover exactly that region -- a target that
IS three columns is reproduced by three columns, which is loud precisely
where the spread signal is quiet. This measures whether the pair, run
together with no privileged knowledge, covers the range neither covers alone.

Reported per k, with an honest false-positive column: a screen that fires on
honest labels is worse than no screen, so the same checks run against a
genuinely honest target at every setting.

Run:  python scripts/phase28_audit_coverage.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard, tertiles  # noqa: E402

OUT = ROOT / "outputs" / "phase28"
KS = [1, 2, 3, 4, 5, 8, 12, 20]
N, P, SEED = 2000, 40, 42


def circular(X: pd.DataFrame, k: int, seed: int):
    rng = np.random.default_rng(seed)
    cols = list(rng.choice(X.columns, size=min(k, X.shape[1]), replace=False))
    z = (X[cols] - X[cols].mean()) / X[cols].std().replace(0, 1)
    return tertiles(z.sum(axis=1).fillna(0.0)), cols


def verdicts(X, y) -> dict:
    lg = LeakGuard(X, y, seeds=(SEED,)).subset_reconstruction()
    lg.model_family_spread()
    out = {}
    for r in lg.results:
        out[r.name] = r.verdict
    return out


def fired(v: dict, name: str) -> bool:
    return v.get(name) in ("fail", "warn")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    Xs, yh = make_classification(n_samples=N, n_features=P, n_informative=12,
                                 n_redundant=6, n_classes=3, random_state=SEED)
    X = pd.DataFrame(Xs, columns=[f"f{i}" for i in range(P)])
    y_honest = pd.Series(yh).astype(str)

    print(f"n={N}  p={P}\n")
    print(f"{'k':>3} {'subset':>10} {'spread':>10} {'either':>10}")
    rows = []
    for k in KS:
        y, cols = circular(X, k, SEED)
        if y is None:
            continue
        v = verdicts(X, y)
        a, b = fired(v, "subset_reconstruction"), fired(v, "model_family_spread")
        rows.append({"k": k, "subset": v.get("subset_reconstruction"),
                     "spread": v.get("model_family_spread"),
                     "subset_fired": a, "spread_fired": b,
                     "either_fired": a or b, "planted": cols})
        print(f"{k:>3} {str(a):>10} {str(b):>10} {str(a or b):>10}")

    print("\nfalse-positive check on an honest label:")
    vh = verdicts(X, y_honest)
    fa, fb = fired(vh, "subset_reconstruction"), fired(vh, "model_family_spread")
    print(f"    subset_reconstruction -> {vh.get('subset_reconstruction')}")
    print(f"    model_family_spread   -> {vh.get('model_family_spread')}")
    print(f"    either fires on honest data: {fa or fb}")

    cov = sum(r["either_fired"] for r in rows) / max(1, len(rows))
    sub_only = [r["k"] for r in rows if r["subset_fired"] and not r["spread_fired"]]
    spr_only = [r["k"] for r in rows if r["spread_fired"] and not r["subset_fired"]]
    miss = [r["k"] for r in rows if not r["either_fired"]]
    print(f"\ncombined coverage: {cov:.0%} of tested k")
    print(f"  caught only by subset_reconstruction: k={sub_only}")
    print(f"  caught only by model_family_spread:   k={spr_only}")
    print(f"  missed by both:                       k={miss}")

    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "n": N, "p": P, "k_tested": KS, "rows": rows,
               "combined_coverage": round(float(cov), 4),
               "subset_only_k": sub_only, "spread_only_k": spr_only,
               "missed_k": miss,
               "false_positive_on_honest": bool(fa or fb),
               "honest_verdicts": vh}
    (OUT / "audit_coverage.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {(OUT / 'audit_coverage.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
