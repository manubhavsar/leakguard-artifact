#!/usr/bin/env python3
"""Phase 45: does the signal survive changing which models represent a family?

The detector rests on one family outperforming another, which invites the
obvious objection: perhaps it works only because the flexible family happened
to be represented by models that fit this geometry badly. If swapping a random
forest for gradient boosting, or logistic regression for a linear SVM, changed
the verdict, the statistic would be measuring the model choice rather than the
label.

Every combination of one linear and one flexible representative is run on the
same circular and honest labels, and the spread is reported for each. The claim
under test is not that the numbers agree -- they will not, since the models
differ -- but that the ordering does: circular above honest, in every pairing.

Run:  python scripts/phase45_family_robustness.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from leakguard import LeakGuard, _pipe, tertiles                   # noqa: E402

OUT = ROOT / "outputs" / "phase45"
SEED = 42
N, P, K = 1500, 40, 8

LINEAR = {
    "logistic":   lambda s: LogisticRegression(max_iter=3000, random_state=s),
    "ridge":      lambda s: RidgeClassifier(random_state=s),
    "linear_svm": lambda s: LinearSVC(random_state=s, max_iter=5000),
}
FLEXIBLE = {
    "random_forest": lambda s: RandomForestClassifier(n_estimators=200,
                                                      random_state=s, n_jobs=-1),
    "extra_trees":   lambda s: ExtraTreesClassifier(n_estimators=200,
                                                    random_state=s, n_jobs=-1),
    "boosting":      lambda s: HistGradientBoostingClassifier(random_state=s),
}


def build(rng):
    X = pd.DataFrame(rng.normal(size=(N, P)), columns=[f"f{j}" for j in range(P)])
    cols = list(rng.choice(X.columns, size=K, replace=False))
    Z = ((X[cols] - X[cols].mean()) / X[cols].std().replace(0, 1)).fillna(0).to_numpy()
    y_circ = tertiles(pd.Series(Z.sum(axis=1)))
    latent = rng.normal(size=(N, 3))
    Xv = X.to_numpy().copy()
    for j in range(6):
        Xv[:, j] = latent[:, j % 3] + rng.normal(scale=1.5, size=N)
    X = pd.DataFrame(Xv, columns=X.columns)
    hon = latent @ rng.normal(size=3) + rng.normal(scale=1.2, size=N)
    return X, y_circ, tertiles(pd.Series(hon))


def acc(lg, model):
    return float(np.mean(lg._cv_accuracy(_pipe(model))))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"n={N} p={P} k={K}\n")
    print(f"{'linear':<12}{'flexible':<16}{'spread(circ)':>14}{'spread(hon)':>13}"
          f"{'margin':>9}  order")
    print("-" * 70)

    for sd in (SEED, SEED + 1):
        rng = np.random.default_rng(sd)
        X, yc, yh = build(rng)
        if yc is None or yh is None:
            continue
        lgc = LeakGuard(X, pd.Series(yc).reset_index(drop=True), seeds=(sd,))
        lgh = LeakGuard(X, pd.Series(yh).reset_index(drop=True), seeds=(sd,))
        ac = {n: acc(lgc, f(sd)) for n, f in {**LINEAR, **FLEXIBLE}.items()}
        ah = {n: acc(lgh, f(sd)) for n, f in {**LINEAR, **FLEXIBLE}.items()}
        for ln in LINEAR:
            for fx in FLEXIBLE:
                sc = ac[ln] - ac[fx]
                sh = ah[ln] - ah[fx]
                rows.append({"seed": sd, "linear": ln, "flexible": fx,
                             "spread_circular": round(sc, 4),
                             "spread_honest": round(sh, 4),
                             "margin": round(sc - sh, 4),
                             "order_correct": bool(sc > sh)})
                if sd == SEED:
                    print(f"{ln:<12}{fx:<16}{sc:>+14.4f}{sh:>+13.4f}"
                          f"{sc-sh:>+9.4f}  {'ok' if sc > sh else 'INVERTED'}",
                          flush=True)
        (OUT / "family_robustness.json").write_text(json.dumps(
            {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
             "n": N, "p": P, "k": K, "rows": rows}, indent=2))

    ok = sum(r["order_correct"] for r in rows)
    m = [r["margin"] for r in rows]
    print("\n" + "=" * 70)
    print(f"  pairings tested            : {len(rows)} "
          f"({len(LINEAR)} linear x {len(FLEXIBLE)} flexible x 2 seeds)")
    print(f"  circular above honest in   : {ok}/{len(rows)}")
    print(f"  margin: min {min(m):+.4f}  median {np.median(m):+.4f}  max {max(m):+.4f}")
    print(f"\nwrote {(OUT / 'family_robustness.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
