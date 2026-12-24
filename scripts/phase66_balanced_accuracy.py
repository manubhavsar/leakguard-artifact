#!/usr/bin/env python3
"""Phase 66: does the verdict survive a metric suited to class imbalance?

A reviewer noted that accuracy is a weak metric on skewed labels, citing
Climate with a base rate of 0.915. The screen measures every model by
accuracy. This reruns the frozen default rule with balanced accuracy in its
place, on every decidable entry whose majority class exceeds 70% of rows, for
both the published and the constructed label, and compares verdicts. It does the
same with log-loss, where the spread is the fall in log-loss from the best
flexible model to the linear one. The abstention cut tau = 0.02 was set for
accuracy and is applied to log-loss unchanged.

The swap is made by replacing the scoring function the library imports; the
models, folds, anchors and thresholds are unchanged.

Run:  python scripts/phase66_balanced_accuracy.py
Writes outputs/phase66/balanced_accuracy.json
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
import leakguard                                                   # noqa: E402
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss  # noqa: E402
from sklearn.model_selection import StratifiedKFold                # noqa: E402

OUT = ROOT / "outputs" / "phase66"
SKEW = 0.70


def screen(X, y, metric):
    leakguard.accuracy_score = metric
    lg = leakguard.LeakGuard(X, y, seeds=(42,))
    lg.calibrated_spread()
    r = [x for x in lg.results if x.name == "calibrated_spread"][0]
    leakguard.accuracy_score = accuracy_score
    return r.verdict, r.numbers.get("ratio")


def neg_log_loss(self, model, X=None, y=None, groups="default"):
    """Stands in for LeakGuard._cv_accuracy: same folds, minus the log-loss."""
    X = self.X if X is None else X
    y = self.y if y is None else y
    out = []
    for seed in self.seeds:
        for tr, te in StratifiedKFold(self.folds, shuffle=True, random_state=seed).split(X, y):
            model.fit(X.iloc[tr], y.iloc[tr])
            out.append(-log_loss(y.iloc[te], model.predict_proba(X.iloc[te]),
                                 labels=model.classes_))
    return out


def screen_log_loss(X, y):
    keep = leakguard.LeakGuard._cv_accuracy
    leakguard.LeakGuard._cv_accuracy = neg_log_loss
    try:
        return screen(X, y, accuracy_score)
    finally:
        leakguard.LeakGuard._cv_accuracy = keep


def main() -> int:
    from phase38_baselines_full import circular_label
    from phase64_anchor_variance import load
    OUT.mkdir(parents=True, exist_ok=True)
    names = json.loads((ROOT / "outputs/phase70/suite_summary.json")
                       .read_text())["decidable"]
    rows = []
    for name in names:
        X, y = load(name)
        X, y = X.reset_index(drop=True), pd.Series(y).reset_index(drop=True)
        base = float(y.value_counts(normalize=True).max())
        if base <= SKEW:
            continue
        yc, _ = circular_label(X)
        yc = pd.Series(yc).reset_index(drop=True)
        r = {"dataset": name, "base_rate": round(base, 4)}
        for lab, yy in (("published", y), ("constructed", yc)):
            va, ra = screen(X, yy, accuracy_score)
            vb, rb = screen(X, yy, balanced_accuracy_score)
            vl, rl = screen_log_loss(X, yy)
            r[lab] = {"accuracy": [va, ra], "balanced": [vb, rb], "agree": va == vb,
                      "log_loss": [vl, rl], "log_loss_agree": va == vl}
        rows.append(r)
        print(f"  {name:<22} base {base:.3f}  published {r['published']['accuracy'][0]:>12}"
              f" -> {r['published']['balanced'][0]:<12}  constructed "
              f"{r['constructed']['accuracy'][0]:>12} -> {r['constructed']['balanced'][0]}"
              f"   log-loss {r['published']['log_loss']} {r['constructed']['log_loss']}",
              flush=True)
    agree = sum(r[l]["agree"] for r in rows for l in ("published", "constructed"))
    total = 2 * len(rows)
    pub_fail_bal = sum(r["published"]["balanced"][0] == "fail" for r in rows)
    print(f"\nskewed decidable entries: {len(rows)}  verdict agreement {agree}/{total}"
          f"  published fail under balanced accuracy: {pub_fail_bal}")
    (OUT / "balanced_accuracy.json").write_text(json.dumps({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "skew_threshold": SKEW, "entries": len(rows),
        "verdict_agreement": agree, "verdict_total": total,
        "published_fail_under_balanced": pub_fail_bal,
        "log_loss_agreement": sum(r[l]["log_loss_agree"] for r in rows
                                  for l in ("published", "constructed")),
        "published_fail_under_log_loss": [r["dataset"] for r in rows
                                          if r["published"]["log_loss"][0] == "fail"],
        "rows": rows}, indent=2))
    print(f"wrote {(OUT / 'balanced_accuracy.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
