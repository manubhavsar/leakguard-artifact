#!/usr/bin/env python3
"""Phase 34: does a sequence model over per-segment contours beat aggregation?

Tanveer et al. (2019b) report their headline AUC 0.83 from a 1D CNN over
per-sentence prosodic contours. Everything this project reports instead
aggregates each talk to means and standard deviations, which throws the
temporal axis away. Two objections follow, and they deserve a measurement
rather than an argument:

  1. maybe the aggregation is what limits the acoustic result, not the signal
  2. maybe "we did not use deep learning" is an unexamined gap

So this trains a 1D CNN over the per-segment eGeMAPS sequence for each talk --
the same architecture family as the reference work, on the same 1,854 talks,
under the same speaker-disjoint repeated-CV protocol and the same label as
every other number in the paper -- and compares it against talk-level
aggregation of the identical features.

The comparison is deliberately fair to the CNN:

  same folds        Both arms see identical speaker-disjoint splits and seeds,
                    so the difference is architecture, not partitioning.

  same features     The CNN sees the per-segment sequence; the baseline sees
                    mean and SD of those same columns. No extra information is
                    given to either side.

  inner validation  The CNN gets early stopping on a held-out slice of each
                    training fold. The baseline gets no such tuning.

A negative result here is a real result: it would say the acoustic ceiling is
a property of the signal, not of how it was summarised.

Run:  python scripts/phase34_sequence_cnn.py [--epochs 40] [--maxlen 200]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase34"
SEEDS = (42, 43)
FOLDS = 5
LABEL_ORDER = ["Low", "Medium", "High"]


def load(maxlen: int):
    import torch
    seg = pd.read_parquet(ROOT / "data" / "acoustic" /
                          "tedlium_segment_features.parquet")
    lab = pd.read_csv(PROC / "ted_engagement_dataset.csv")
    lab = lab[lab.tedlium_talk_id.notna()].copy()

    feats = [c for c in seg.columns if c not in ("segment_id", "talk_id", "split")]
    seg = seg.sort_values(["talk_id", "segment_id"])
    keep = set(lab.tedlium_talk_id)
    seg = seg[seg.talk_id.isin(keep)]

    # (n_talks, n_feats, maxlen); truncate the tail, pad short talks with zeros
    order, seqs, aggs = [], [], []
    for tid, g in seg.groupby("talk_id", sort=True):
        a = g[feats].to_numpy(dtype=np.float32)
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        aggs.append(np.concatenate([a.mean(0), a.std(0)]))
        if len(a) >= maxlen:
            a = a[:maxlen]
        else:
            a = np.vstack([a, np.zeros((maxlen - len(a), a.shape[1]), np.float32)])
        seqs.append(a.T)                       # (n_feats, maxlen)
        order.append(tid)

    X = np.stack(seqs)
    A = np.stack(aggs)
    lab = lab.set_index("tedlium_talk_id").loc[order].reset_index()
    y = pd.Categorical(lab.engagement_label, categories=LABEL_ORDER,
                       ordered=True).codes.astype(np.int64)
    groups = lab.speaker.to_numpy()
    print(f"  talks {X.shape[0]}  features {X.shape[1]}  maxlen {X.shape[2]}  "
          f"aggregate dims {A.shape[1]}")
    return X, A, y, groups


class CNN(__import__("torch").nn.Module):
    def __init__(self, n_feat: int, n_class: int = 3):
        import torch.nn as nn
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(n_feat, 128, 5, padding=2), nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Conv1d(128, 128, 5, padding=2), nn.ReLU(),
            nn.BatchNorm1d(128),
        )
        self.head = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(256, 64), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(64, n_class))

    def forward(self, x):
        import torch
        h = self.body(x)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], dim=1))


def run_cnn(Xtr, ytr, Xte, epochs, seed):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    torch.manual_seed(seed)
    torch.set_num_threads(2)

    mu = Xtr.mean(axis=(0, 2), keepdims=True)
    sd = Xtr.std(axis=(0, 2), keepdims=True) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Xtr))
    ncut = max(1, int(0.15 * len(idx)))
    va, tr = idx[:ncut], idx[ncut:]

    dev = torch.device("cpu")
    model = CNN(Xtr.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = torch.nn.CrossEntropyLoss()
    dl = DataLoader(TensorDataset(torch.tensor(Xtr[tr]), torch.tensor(ytr[tr])),
                    batch_size=32, shuffle=True)
    Xva = torch.tensor(Xtr[va]); yva = torch.tensor(ytr[va])

    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in dl:
            opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(Xva).argmax(1) == yva).float().mean().item()
        if acc > best:
            best, bad = acc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(Xte)).argmax(1).numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--maxlen", type=int, default=200)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import accuracy_score, cohen_kappa_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    print("loading sequences...")
    X, A, y, groups = load(args.maxlen)

    res = {"cnn": {"acc": [], "qwk": []}, "aggregate": {"acc": [], "qwk": []}}
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(cv.split(X, y, groups)):
            pc = run_cnn(X[tr], y[tr], X[te], args.epochs, seed)
            res["cnn"]["acc"].append(accuracy_score(y[te], pc))
            res["cnn"]["qwk"].append(cohen_kappa_score(y[te], pc, weights="quadratic"))

            base = Pipeline([("imp", SimpleImputer(strategy="median")),
                             ("sc", StandardScaler()),
                             ("clf", HistGradientBoostingClassifier(random_state=seed))])
            base.fit(A[tr], y[tr]); pb = base.predict(A[te])
            res["aggregate"]["acc"].append(accuracy_score(y[te], pb))
            res["aggregate"]["qwk"].append(cohen_kappa_score(y[te], pb, weights="quadratic"))
            print(f"  seed {seed} fold {k}: CNN acc {res['cnn']['acc'][-1]:.4f} "
                  f"qwk {res['cnn']['qwk'][-1]:+.4f} | agg acc "
                  f"{res['aggregate']['acc'][-1]:.4f} qwk "
                  f"{res['aggregate']['qwk'][-1]:+.4f}", flush=True)

    from scipy import stats
    summary = {}
    for arm in res:
        summary[arm] = {m: {"mean": round(float(np.mean(res[arm][m])), 4),
                            "std": round(float(np.std(res[arm][m])), 4)}
                        for m in ("acc", "qwk")}
    t_acc, p_acc = stats.ttest_rel(res["cnn"]["acc"], res["aggregate"]["acc"])
    t_qwk, p_qwk = stats.ttest_rel(res["cnn"]["qwk"], res["aggregate"]["qwk"])

    print("\n" + "=" * 66)
    for arm in ("cnn", "aggregate"):
        s = summary[arm]
        print(f"  {arm:<10} acc {s['acc']['mean']:.4f} +/- {s['acc']['std']:.4f}"
              f"   QWK {s['qwk']['mean']:+.4f} +/- {s['qwk']['std']:.4f}")
    print(f"\n  paired CNN - aggregate: "
          f"acc {np.mean(res['cnn']['acc']) - np.mean(res['aggregate']['acc']):+.4f} "
          f"(p={p_acc:.4f}); QWK "
          f"{np.mean(res['cnn']['qwk']) - np.mean(res['aggregate']['qwk']):+.4f} "
          f"(p={p_qwk:.4f})")

    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "n_talks": int(len(y)), "maxlen": args.maxlen,
               "epochs_max": args.epochs,
               "architecture": "Conv1d(93->128,k5)-BN-Conv1d(128->128,k5)-BN, "
                               "mean+max pool, MLP head; Adam 1e-3, early stop",
               "protocol": f"speaker-disjoint StratifiedGroupKFold, {FOLDS} folds "
                           f"x {len(SEEDS)} seeds, identical folds for both arms",
               "summary": summary,
               "paired_tests": {"acc": {"t": round(float(t_acc), 4),
                                        "p": round(float(p_acc), 5)},
                                "qwk": {"t": round(float(t_qwk), 4),
                                        "p": round(float(p_qwk), 5)}},
               "folds": res}
    (OUT / "sequence_cnn.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {(OUT / 'sequence_cnn.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
