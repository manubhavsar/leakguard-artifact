#!/usr/bin/env python3
"""Phase 62: the localiser against standard feature-ranking methods.

Reviewers asked whether the localiser does better than the feature-selection
tools a practitioner already has. This reruns the exact 150 controlled cases of
phase 39 and ranks features five ways:

  ours         mean |standardised logistic coefficient| over five folds
  l1           |coefficient| of L1-penalised logistic regression, C by 3-fold CV
               (Tibshirani 1996)
  permutation  permutation importance of a random forest on a 30% held-out
               split (Breiman 2001)
  mutual_info  mutual information between each feature and the label
  rf_impurity  random-forest impurity importance

Every ranking is cut by the same rule the localiser uses, the largest relative
gap among the top 25, so no method gets a cut tuned to its own scale. Recall at
the true k is also reported, since it measures the ranking without any cut.
The baselines are fit on the full data and ours on folds, which favours them.

Signal retention is accuracy on a second constructed target, built on columns
the leak does not use, before and after removing each method's selected set.

Run:  python scripts/phase62_localiser_baselines.py [--workers 3]
Writes outputs/phase62/localiser_baselines.json
"""
from __future__ import annotations

import argparse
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
from leakguard import LeakGuard, _families                         # noqa: E402
from phase39_localization_removal import build_case, acc, SEED     # noqa: E402

OUT = ROOT / "outputs" / "phase62"
METHODS = ["ours", "l1", "permutation", "mutual_info", "rf_impurity"]


def gap_cut(scores: np.ndarray, max_k: int = 25) -> int:
    """The localiser's own rule: largest multiplicative drop in the top max_k."""
    v = np.sort(np.maximum(scores, 1e-9))[::-1]
    cap = min(max_k, len(v) - 1)
    if cap < 1:
        return len(v)
    gaps = v[:cap] / np.maximum(v[1:cap + 1], 1e-12)
    return int(np.argmax(gaps)) + 1


def rank_scores(method: str, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    if method == "ours":
        lg = LeakGuard(X, y, seeds=(SEED,))
        lg.localize_leak(k=X.shape[1])          # full ranking, no cut
        r = [x for x in lg.results if x.name == "localize_leak"][0]
        # rebuild the full importance vector from the fold-averaged fits
        imp = np.zeros(X.shape[1])
        from sklearn.model_selection import StratifiedKFold
        from leakguard import _pipe
        from sklearn.linear_model import LogisticRegression
        n = 0
        for tr, _ in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
            p = _pipe(LogisticRegression(max_iter=3000, random_state=SEED))
            p.fit(X.iloc[tr], y.iloc[tr])
            imp += np.abs(p[-1].coef_).mean(axis=0); n += 1
        return imp / n
    Xs = StandardScaler().fit_transform(X)
    if method == "l1":
        m = LogisticRegressionCV(Cs=[0.01, 0.03, 0.1, 0.3, 1.0], cv=3,
                                 penalty="l1", solver="saga", max_iter=3000,
                                 random_state=SEED)
        m.fit(Xs, y)
        return np.abs(m.coef_).mean(axis=0)
    if method == "mutual_info":
        return mutual_info_classif(Xs, y, random_state=SEED)
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1)
    if method == "rf_impurity":
        rf.fit(Xs, y)
        return rf.feature_importances_
    if method == "permutation":
        Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=0.3,
                                              stratify=y, random_state=SEED)
        rf.fit(Xtr, ytr)
        pi = permutation_importance(rf, Xte, yte, n_repeats=5,
                                    random_state=SEED, n_jobs=1)
        return pi.importances_mean
    raise ValueError(method)


def one_case(args):
    i, cfg = args
    rng = np.random.default_rng(SEED + i)
    X, yc, yh, planted = build_case(rng, **cfg)
    if yc is None or yh is None:
        return None
    yc = pd.Series(yc).reset_index(drop=True)
    yh = pd.Series(yh).reset_index(drop=True)
    P = set(planted)
    hon_all = acc(X, yh)
    out = {"case": i, **cfg, "planted": planted, "acc_second_all": round(hon_all, 4),
           "methods": {}}
    for m in METHODS:
        t0 = time.time()
        try:
            sc = rank_scores(m, X, yc)
        except Exception as exc:                                   # noqa: BLE001
            out["methods"][m] = {"error": type(exc).__name__}
            continue
        order = np.argsort(sc)[::-1]
        ranked = [str(X.columns[j]) for j in order]
        kcut = gap_cut(sc)
        S = set(ranked[:kcut])
        tp = len(P & S)
        prec = tp / max(len(S), 1)
        rec = tp / len(P)
        f1 = 0.0 if tp == 0 else 2 * prec * rec / (prec + rec)
        keep = [c for c in X.columns if c not in S]
        cut = acc(X[keep], yh) if keep else float("nan")
        out["methods"][m] = {
            "k_selected": kcut, "precision": round(prec, 4),
            "recall": round(rec, 4), "f1": round(f1, 4),
            "exact_set": int(S == P), "n_wrong": len(S - P),
            "recall_at_k": round(len(P & set(ranked[:len(P)])) / len(P), 4),
            "acc_second_cut": round(cut, 4),
            "seconds": round(time.time() - t0, 2)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=150)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # the phase 39 grid, drawn identically
    rng0 = np.random.default_rng(SEED)
    grid = []
    for _ in range(a.cases):
        grid.append(dict(
            n=int(rng0.choice([600, 1200, 2000])),
            p=int(rng0.choice([15, 30, 60])),
            k=int(rng0.choice([2, 3, 4, 5, 8, 12])),
            corr=float(rng0.choice([0.0, 0.3, 0.6])),
            noise=float(rng0.choice([0.0, 0.3, 0.7])),
            weighted=bool(rng0.choice([False, True]))))

    p39 = json.loads((ROOT / "outputs/phase39/localization_removal.json").read_text())
    ref = {tuple(sorted(r["planted"])): r for r in p39["rows"]}

    rows = []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(one_case, list(enumerate(grid, 1))):
            if r is None:
                continue
            r["matches_phase39"] = tuple(sorted(r["planted"])) in ref
            rows.append(r)
            if len(rows) % 10 == 0:
                print(f"  {len(rows)} cases", flush=True)
                (OUT / "localiser_baselines.json").write_text(
                    json.dumps({"rows": rows}, indent=2))

    summary = {}
    for m in METHODS:
        v = [r["methods"][m] for r in rows if "error" not in r["methods"].get(m, {"error": 1})]
        if not v:
            continue
        d = pd.DataFrame(v)
        second_drop = np.mean([r["acc_second_all"] - r["methods"][m]["acc_second_cut"]
                               for r in rows if "error" not in r["methods"].get(m, {"error": 1})])
        summary[m] = {
            "n": len(d),
            "precision": round(float(d.precision.mean()), 4),
            "recall": round(float(d.recall.mean()), 4),
            "f1": round(float(d.f1.mean()), 4),
            "exact_set": int(d.exact_set.sum()),
            "cases_with_a_wrong_column": int((d.n_wrong > 0).sum()),
            "recall_at_k": round(float(d.recall_at_k.mean()), 4),
            "second_target_accuracy_drop": round(float(second_drop), 4),
            "median_seconds": round(float(d.seconds.median()), 3)}

    print(f"\n{'method':<13}{'prec':>7}{'rec':>7}{'F1':>7}{'exact':>7}{'wrong':>7}"
          f"{'R@k':>7}{'2nd drop':>10}{'sec':>7}")
    for m, s in summary.items():
        print(f"{m:<13}{s['precision']:>7.3f}{s['recall']:>7.3f}{s['f1']:>7.3f}"
              f"{s['exact_set']:>7}{s['cases_with_a_wrong_column']:>7}"
              f"{s['recall_at_k']:>7.3f}{s['second_target_accuracy_drop']:>10.4f}"
              f"{s['median_seconds']:>7.2f}")
    print(f"\ncases matching phase 39 planted sets: "
          f"{sum(r['matches_phase39'] for r in rows)}/{len(rows)}")
    (OUT / "localiser_baselines.json").write_text(json.dumps({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_cases": len(rows), "summary": summary, "rows": rows}, indent=2))
    print(f"wrote {(OUT / 'localiser_baselines.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
