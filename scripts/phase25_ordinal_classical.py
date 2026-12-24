#!/usr/bin/env python3
"""Phase 25: does modelling ordinality help, independent of architecture?

Phase 24 showed a CORAL head beating an identical MLP with a nominal softmax
(+0.028 QWK, p=0.002). That is a controlled comparison, but both arms are
neural, so it cannot separate "ordinal structure helps" from "this particular
network likes this particular head".

The cheap decisive test is in the classical family, where the same contrast
exists with none of the architectural machinery: proportional-odds ordinal
logistic regression (McCullagh's cumulative-link model) against ordinary
multinomial logistic regression, on identical features and identical folds.
One models the ordering, the other does not; nothing else differs.

If ordinality helps in both families, the effect is a property of the task
rather than of any architecture -- which is what the paper's evaluation
argument predicts and what a reviewer would want established before believing
the neural result.

Also fits CORN (Shi, Cao & Raschka 2023), which keeps CORAL's K-1 binary
subtasks but drops the shared-weight constraint, letting each head model a
conditional probability P(y > r_k | y > r_{k-1}) and recovering rank
consistency through the chain rule instead of through tied weights.

Run:  python scripts/phase25_ordinal_classical.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import ttest_rel
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, mean_absolute_error
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.miscmodels.ordinal_model import OrderedModel

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase25"

ORDER = ["Low", "Medium", "High"]
ORD = {k: i for i, k in enumerate(ORDER)}
K = len(ORDER)
SEEDS = [42, 43, 44, 45]
FOLDS = 5
# The cumulative-link model is fit by full-rank MLE, so it cannot take 1,000
# collinear columns. Both classical arms get the same PCA basis, so the
# ordinal-vs-nominal contrast stays the only difference between them.
N_COMP = 60
EPOCHS = 120
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ----------------------------------------------------------------- CORN
class Corn(nn.Module):
    """K-1 unconstrained heads; consistency from the probability chain rule."""

    def __init__(self, d_in: int, hidden=(256, 128), p_drop=0.3):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(),
                       nn.Dropout(p_drop)]
            d = h
        self.body = nn.Sequential(*layers)
        self.heads = nn.Linear(d, K - 1)          # no weight sharing

    def forward(self, x):
        return self.heads(self.body(x))


def corn_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Each head trains only on the conditional subset {y > r_{k-1}}."""
    total, n_terms = 0.0, 0
    for k in range(K - 1):
        mask = torch.ones_like(y, dtype=torch.bool) if k == 0 else (y > k - 1)
        if mask.sum() < 2:
            continue
        target = (y[mask] > k).float()
        total = total + nn.functional.binary_cross_entropy_with_logits(
            logits[mask, k], target)
        n_terms += 1
    return total / max(1, n_terms)


def corn_predict(logits: torch.Tensor) -> np.ndarray:
    probs = torch.sigmoid(logits)
    cum = torch.cumprod(probs, dim=1)              # chain rule -> monotone
    return (cum > 0.5).sum(dim=1).cpu().numpy()


def fit_corn(Xtr, ytr, Xte, seed: int) -> np.ndarray:
    torch.manual_seed(seed); np.random.seed(seed)
    m = Corn(Xtr.shape[1]).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    xb = torch.tensor(Xtr, dtype=torch.float32, device=DEV)
    yb = torch.tensor(ytr, dtype=torch.long, device=DEV)
    n, bs = len(xb), min(128, len(xb))
    m.train()
    for _ in range(EPOCHS):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            corn_loss(m(xb[idx]), yb[idx]).backward()
            opt.step()
        sched.step()
    m.eval()
    with torch.no_grad():
        return np.clip(corn_predict(m(torch.tensor(Xte, dtype=torch.float32,
                                                   device=DEV))), 0, K - 1)


# ------------------------------------------------------------- classical
def fit_ordinal_logit(Xtr, ytr, Xte) -> np.ndarray:
    try:
        mod = OrderedModel(ytr, Xtr, distr="logit")
        res = mod.fit(method="lbfgs", maxiter=400, disp=False)
        return np.asarray(res.model.predict(res.params, exog=Xte)).argmax(axis=1)
    except Exception:                                       # noqa: BLE001
        return np.full(len(Xte), 1)                         # middle class


def fit_multinomial(Xtr, ytr, Xte) -> np.ndarray:
    lr = LogisticRegression(max_iter=3000, random_state=0)
    lr.fit(Xtr, ytr)
    return lr.predict(Xte)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    tf = pd.read_csv(PROC / "text_features.csv")
    af = pd.read_csv(PROC / "acoustic_features.csv")
    m = (d[["talk_id", "speaker", "engagement_label"]]
         .merge(tf, on="talk_id").merge(af, on="talk_id")
         .dropna(subset=["engagement_label"]).reset_index(drop=True))
    cols = [c for c in m.columns
            if c not in ("talk_id", "speaker", "engagement_label")]
    X, y, g = m[cols], m["engagement_label"], m["speaker"]
    yo = y.map(ORD).to_numpy()
    print(f"talks {len(m)}  features {len(cols)}  PCA->{N_COMP}  device {DEV}")

    names = ["ordinal_logit", "multinomial_logit", "corn_mlp"]
    res = {n: {"acc": [], "qwk": [], "mae": []} for n in names}

    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, g):
            imp = SimpleImputer(strategy="median").fit(X.iloc[tr])
            sc = StandardScaler().fit(imp.transform(X.iloc[tr]))
            Xtr_full = sc.transform(imp.transform(X.iloc[tr])).astype(np.float32)
            Xte_full = sc.transform(imp.transform(X.iloc[te])).astype(np.float32)
            pca = PCA(n_components=N_COMP, random_state=seed).fit(Xtr_full)
            Xtr_p, Xte_p = pca.transform(Xtr_full), pca.transform(Xte_full)

            preds = {
                "ordinal_logit": fit_ordinal_logit(Xtr_p, yo[tr], Xte_p),
                "multinomial_logit": fit_multinomial(Xtr_p, yo[tr], Xte_p),
                "corn_mlp": fit_corn(Xtr_full, yo[tr], Xte_full, seed),
            }
            for n, p in preds.items():
                res[n]["acc"].append(accuracy_score(yo[te], p))
                res[n]["qwk"].append(cohen_kappa_score(yo[te], p,
                                                       weights="quadratic"))
                res[n]["mae"].append(mean_absolute_error(yo[te], p))
        print(f"  seed {seed} done", flush=True)

    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "n_talks": int(len(m)), "n_features": len(cols),
               "pca_components": N_COMP,
               "protocol": f"speaker-disjoint, {FOLDS} folds x {len(SEEDS)} seeds",
               "results": {}}
    print("\n" + "=" * 62)
    for n in names:
        r = res[n]
        payload["results"][n] = {
            k: {"mean": round(float(np.mean(v)), 4),
                "std": round(float(np.std(v)), 4),
                "values": [round(float(x), 4) for x in v]}
            for k, v in r.items()}
        print(f"  {n:<20} acc {np.mean(r['acc']):.4f}  "
              f"QWK {np.mean(r['qwk']):+.4f}  MAE {np.mean(r['mae']):.4f}")

    print("\n  ordinal vs nominal, classical family:")
    payload["ordinal_vs_nominal_classical"] = {}
    for metric in ("qwk", "acc", "mae"):
        a = np.array(res["ordinal_logit"][metric])
        b = np.array(res["multinomial_logit"][metric])
        t = ttest_rel(a, b)
        payload["ordinal_vs_nominal_classical"][metric] = {
            "diff": round(float(a.mean() - b.mean()), 4),
            "p": round(float(t.pvalue), 5),
            "significant_at_0.05": bool(t.pvalue < 0.05)}
        print(f"    {metric:<4} {a.mean()-b.mean():+.4f}  p={t.pvalue:.4f}"
              f"{'  SIG' if t.pvalue < 0.05 else '  n.s.'}")

    (OUT / "ordinal_classical.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {(OUT / 'ordinal_classical.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
