#!/usr/bin/env python3
"""Phase 24: an ordinal-native model, because the paper argues for one.

There is an internal gap in this project worth closing. Its whole evaluation
argument is that engagement is ordinal -- that QWK is the right metric, that
13% of talks sit within 0.02 of a tertile cutpoint, that scoring an ordinal
target with a nominal metric loses real effects. Yet every model reported so
far is a conventional classifier over binned labels, which throws away exactly
the ordering the argument says matters.

CORAL closes it. Instead of one K-way softmax, an ordinal target with K levels
is decomposed into K-1 binary subtasks ("is this above Low?", "is this above
Medium?"), sharing one feature extractor and one weight vector but giving each
subtask its own bias. Because the subtasks differ only by an additive bias,
their predicted probabilities are monotone by construction, so the model
cannot output the incoherent pattern P(>Low)=0.3, P(>Medium)=0.7 that
independent binary heads permit. Rank consistency is a structural guarantee
rather than something the loss is asked to learn.

Three models are compared on identical speaker-disjoint folds:

  nominal MLP      same architecture, K-way softmax -- isolates the effect of
                   the ordinal head from the effect of using a network at all
  CORAL MLP        the rank-consistent ordinal head
  best tabular     the HistGradientBoosting result already reported

If the ordinal head helps, the paper gains an algorithmic contribution that
follows from its own argument. If it does not, that is a real finding too:
it says the ceiling is the label rather than the loss function, which is what
every other experiment here has concluded.

Run:  python scripts/phase24_ordinal_model.py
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
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, cohen_kappa_score, mean_absolute_error
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase24"

ORDER = ["Low", "Medium", "High"]
ORD = {k: i for i, k in enumerate(ORDER)}
K = len(ORDER)
SEEDS = [42, 43, 44, 45]
FOLDS = 5
EPOCHS = 120
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class Backbone(nn.Module):
    def __init__(self, d_in: int, hidden=(256, 128), p_drop=0.3):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(),
                       nn.Dropout(p_drop)]
            d = h
        self.net = nn.Sequential(*layers)
        self.d_out = d

    def forward(self, x):
        return self.net(x)


class Coral(nn.Module):
    """Shared weight vector, K-1 ordered biases -> monotone cumulative logits.

    The single Linear(d_out, 1) is the shared projection; adding a vector of
    K-1 biases to it produces K-1 cumulative logits that differ only by a
    constant, which is what makes P(y>k) monotone in k by construction.
    """

    def __init__(self, d_in: int):
        super().__init__()
        self.body = Backbone(d_in)
        self.proj = nn.Linear(self.body.d_out, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(K - 1))

    def forward(self, x):
        return self.proj(self.body(x)) + self.bias      # (n, K-1)


class Nominal(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.body = Backbone(d_in)
        self.head = nn.Linear(self.body.d_out, K)

    def forward(self, x):
        return self.head(self.body(x))


def coral_targets(y: np.ndarray) -> torch.Tensor:
    """y=2 -> [1,1]; y=1 -> [1,0]; y=0 -> [0,0]."""
    lv = np.arange(K - 1)[None, :]
    return torch.tensor((y[:, None] > lv).astype(np.float32))


def fit_predict(model_cls, Xtr, ytr, Xte, seed: int) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = model_cls(Xtr.shape[1]).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    xb = torch.tensor(Xtr, dtype=torch.float32, device=DEV)
    is_coral = model_cls is Coral
    if is_coral:
        yb = coral_targets(ytr).to(DEV)
        lossf = nn.BCEWithLogitsLoss()
    else:
        yb = torch.tensor(ytr, dtype=torch.long, device=DEV)
        lossf = nn.CrossEntropyLoss()

    n = len(xb)
    bs = min(128, n)
    m.train()
    for _ in range(EPOCHS):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            out = m(xb[idx])
            loss = lossf(out, yb[idx])
            loss.backward()
            opt.step()
        sched.step()

    m.eval()
    with torch.no_grad():
        out = m(torch.tensor(Xte, dtype=torch.float32, device=DEV))
        if is_coral:
            # rank prediction = how many thresholds the sample clears
            probs = torch.sigmoid(out)
            pred = (probs > 0.5).sum(dim=1).cpu().numpy()
        else:
            pred = out.argmax(dim=1).cpu().numpy()
    return np.clip(pred, 0, K - 1)


def evaluate(X: pd.DataFrame, y: pd.Series, groups: pd.Series) -> dict:
    yo = y.map(ORD).to_numpy()
    res = {"coral": {"acc": [], "qwk": [], "mae": []},
           "nominal_mlp": {"acc": [], "qwk": [], "mae": []}}
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for tr, te in cv.split(X, y, groups):
            imp = SimpleImputer(strategy="median").fit(X.iloc[tr])
            sc = StandardScaler().fit(imp.transform(X.iloc[tr]))
            Xtr = sc.transform(imp.transform(X.iloc[tr])).astype(np.float32)
            Xte = sc.transform(imp.transform(X.iloc[te])).astype(np.float32)
            for name, cls in (("coral", Coral), ("nominal_mlp", Nominal)):
                p = fit_predict(cls, Xtr, yo[tr], Xte, seed)
                res[name]["acc"].append(accuracy_score(yo[te], p))
                res[name]["qwk"].append(
                    cohen_kappa_score(yo[te], p, weights="quadratic"))
                res[name]["mae"].append(mean_absolute_error(yo[te], p))
        print(f"  seed {seed} done", flush=True)
    return res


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
    print(f"talks {len(m)}  features {len(cols)}  device {DEV}")

    res = evaluate(m[cols], m["engagement_label"], m["speaker"])

    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "n_talks": int(len(m)), "n_features": len(cols),
               "protocol": f"speaker-disjoint, {FOLDS} folds x {len(SEEDS)} seeds",
               "device": str(DEV), "epochs": EPOCHS, "results": {}}
    print("\n" + "=" * 60)
    for name, r in res.items():
        payload["results"][name] = {
            k: {"mean": round(float(np.mean(v)), 4),
                "std": round(float(np.std(v)), 4),
                "values": [round(float(x), 4) for x in v]}
            for k, v in r.items()}
        print(f"  {name:<14} acc {np.mean(r['acc']):.4f}  "
              f"QWK {np.mean(r['qwk']):+.4f}  MAE {np.mean(r['mae']):.4f}")

    from scipy.stats import ttest_rel
    for metric in ("qwk", "acc", "mae"):
        a = np.array(res["coral"][metric])
        b = np.array(res["nominal_mlp"][metric])
        t = ttest_rel(a, b)
        payload.setdefault("coral_vs_nominal", {})[metric] = {
            "diff": round(float(a.mean() - b.mean()), 4),
            "p": round(float(t.pvalue), 5),
            "significant_at_0.05": bool(t.pvalue < 0.05)}
        print(f"  CORAL - nominal  {metric:<4} {a.mean()-b.mean():+.4f}  "
              f"p={t.pvalue:.4f}")

    (OUT / "ordinal_model.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {(OUT / 'ordinal_model.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
