"""Phase 53 -- why ridge fails on a label that is a linear composite.

Section 4.5 reports that logistic regression and linear SVM recover a planted
linear composite at 0.947 and 0.941, while ridge reaches only 0.736 and inverts
the family ordering on five of six evaluations. The paper states this as a
precondition without explaining it, which leaves an unexplained anomaly inside
the statistic the method depends on.

The hypothesis is mechanical. RidgeClassifier fits one-versus-rest regression
on +/-1 targets. The middle tertile of a composite is not linearly separable
from the union of the two outer tertiles -- it sits between them on the same
axis -- so the middle one-versus-rest problem has no good linear solution and
ridge loses the class. Logistic regression in multinomial mode fits all three
boundaries jointly and does not have this problem.

If the hypothesis holds, ridge should recover a two-class version of the same
composite as well as the others, and should fail only on the three-class one.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase53"
SEED = 42


def composite(X, k=5, n_classes=3, rng=None):
    cols = list(rng.choice(X.columns, size=k, replace=False))
    z = (X[cols] - X[cols].mean()) / X[cols].std().replace(0, 1)
    v = z.sum(axis=1)
    q = np.linspace(0, 1, n_classes + 1)[1:-1]
    return pd.cut(v, [-np.inf, *v.quantile(q), np.inf],
                  labels=[f"C{i}" for i in range(n_classes)]).astype(str), cols


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    X = pd.DataFrame(rng.normal(size=(2000, 40)),
                     columns=[f"f{i}" for i in range(40)])

    models = {
        "logistic regression": LogisticRegression(max_iter=2000),
        "linear SVM": LinearSVC(max_iter=5000),
        "ridge (one-vs-rest)": RidgeClassifier(),
    }

    rows = []
    for n_classes in (2, 3):
        y, _ = composite(X, n_classes=n_classes, rng=np.random.default_rng(SEED))
        for name, m in models.items():
            acc = float(cross_val_score(make_pipeline(StandardScaler(), m),
                                        X, y, cv=5).mean())
            rows.append({"n_classes": n_classes, "model": name,
                         "accuracy": round(acc, 4)})
            print(f"  {n_classes}-class  {name:22s}{acc:.4f}", flush=True)

    # per-class recall for ridge on the three-class composite
    y3, _ = composite(X, n_classes=3, rng=np.random.default_rng(SEED))
    from sklearn.model_selection import cross_val_predict
    pred = cross_val_predict(make_pipeline(StandardScaler(), RidgeClassifier()),
                             X, y3, cv=5)
    recall = {c: round(float((pred[y3 == c] == c).mean()), 4)
              for c in sorted(set(y3))}
    print(f"\n  ridge per-class recall, 3-class composite: {recall}")

    two = {r["model"]: r["accuracy"] for r in rows if r["n_classes"] == 2}
    three = {r["model"]: r["accuracy"] for r in rows if r["n_classes"] == 3}
    confirmed = (two["ridge (one-vs-rest)"] > 0.9
                 and recall[sorted(recall)[1]] < 0.5)

    rep = {"rows": rows, "ridge_per_class_recall_3class": recall,
           "two_class": two, "three_class": three,
           "hypothesis_confirmed": bool(confirmed),
           "explanation": ("RidgeClassifier fits one-versus-rest on +/-1 "
                           "targets. The middle tertile lies between the outer "
                           "two on the composite axis, so no hyperplane "
                           "separates it from their union and ridge loses that "
                           "class. The failure is a property of the "
                           "one-versus-rest reduction on an ordinal cut, not "
                           "of ridge regularisation, and it disappears when "
                           "the same composite is cut into two classes."),
           "seed": SEED}
    (OUT / "ridge_probe.json").write_text(json.dumps(rep, indent=1))
    print(f"\nhypothesis confirmed: {confirmed}")
    print(f"wrote {OUT / 'ridge_probe.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
