#!/usr/bin/env python3
"""Phase 70: every 71-entry number in the paper, from phase 69's verdicts.

Coverage, sensitivity, specificity and paired detection (Table 2), the
separation AUCs on the decidable entries (Table 3, with the Deepchecks score of
phase 65), the cluster bootstrap over collections, and the class-count test.
Nothing is refitted.

Run:  python scripts/phase70_suite_summary.py
Writes outputs/phase70/suite_summary.json
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
J = lambda p: json.loads((ROOT / "outputs" / p).read_text())


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def rate(k, n):
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4), "wilson": wilson(k, n)}


def clusters(groups):
    cl = {}
    for i, g in enumerate(groups):
        ids = {cl[m] for m in g["members"] if m in cl}
        for m in g["members"]:
            cl[m] = f"g{i}"
        for m in cl:
            if cl[m] in ids:
                cl[m] = f"g{i}"
    return cl


def auc(con, pub, rng, boot=2000):
    c, h = np.asarray(con, float), np.asarray(pub, float)
    y = np.r_[np.ones(len(c)), np.zeros(len(c))]
    b = []
    for _ in range(boot):
        i = rng.integers(0, len(c), len(c))
        b.append(roc_auc_score(y, np.r_[c[i], h[i]]))
    return {"auc": round(float(roc_auc_score(y, np.r_[c, h])), 4),
            "ci95": [round(float(q), 4) for q in np.percentile(b, [2.5, 97.5])]}


def main() -> int:
    rows = J("phase69/suite.json")["rows"]
    prov_all = J("phase47/label_provenance.json")
    prov = {r["dataset"]: r["provenance_class"] for r in prov_all["rows"]}
    dec = [r for r in rows if r["status"] == "ok"
           and r["constructed"]["verdict"] not in ("inconclusive", "skipped")]
    for r in dec:
        r["paired"] = r["constructed"]["verdict"] == "fail" and r["published"]["verdict"] == "pass"
    clean = [r for r in dec if prov[r["dataset"]] != "D"]
    ext = [r for r in dec if prov[r["dataset"]] == "E"]
    cnt = lambda rs, lab, v: sum(r[lab]["verdict"] == v for r in rs)

    cl = clusters(prov_all["redundancy_groups"])
    ids = [cl.get(r["dataset"], r["dataset"]) for r in clean]
    uniq = sorted(set(ids)); hit = np.array([r["paired"] for r in clean], float)
    idx = {c: [i for i, x in enumerate(ids) if x == c] for c in uniq}
    rng = np.random.default_rng(7)
    bs = [hit[[i for c in rng.choice(uniq, len(uniq)) for i in idx[c]]].mean()
          for _ in range(20000)]

    base = {r["dataset"]: r for r in J("phase38/baselines_full.json")["rows"]}
    pps = {r["dataset"]: r for r in J("phase65/pps_baseline.json")["rows"]}
    names = [r["dataset"] for r in dec]
    rng = np.random.default_rng(0)
    table = {s: auc([base[n]["circular"][s] for n in names],
                    [base[n]["honest"][s] for n in names], rng)
             for s in base[names[0]]["circular"]}
    table["pps"] = auc([pps[n]["pps_constructed"] for n in names],
                       [pps[n]["pps_published"] for n in names], rng)
    table["calibrated_ratio"] = auc([r["constructed"]["ratio"] for r in dec],
                                    [r["published"]["ratio"] for r in dec], rng)

    rho, p = stats.spearmanr([r["classes"] for r in dec],
                             [r["published"]["ratio"] for r in dec])
    out = {
        "entries": len(rows),
        "not_constructible": [r["dataset"] for r in rows if r["status"] != "ok"],
        "decidable": sorted(names),
        "coverage": rate(len(dec), len(rows)),
        "sensitivity": rate(cnt(dec, "constructed", "fail"), len(dec)),
        "constructed_warn": cnt(dec, "constructed", "warn"),
        "constructed_pass": cnt(dec, "constructed", "pass"),
        "published_fail": [r["dataset"] for r in dec if r["published"]["verdict"] == "fail"],
        "published_warn": [r["dataset"] for r in dec if r["published"]["verdict"] == "warn"],
        "externally_recorded": {"decidable": len(ext), "fail": cnt(ext, "published", "fail"),
                                "warn": cnt(ext, "published", "warn"),
                                "upper_on_fail": wilson(cnt(ext, "published", "fail"), len(ext))[1]},
        "paired_all": rate(sum(r["paired"] for r in dec), len(dec)),
        "paired_excluding_leaked": rate(sum(r["paired"] for r in clean), len(clean)),
        "leaked_decidable": [r["dataset"] for r in dec if prov[r["dataset"]] == "D"],
        "legitimate_deterministic": {r["dataset"]: r["published"]["verdict"]
                                     for r in dec if prov[r["dataset"]] == "T"},
        "collections_excluding_leaked": len(uniq),
        "cluster_bootstrap_95": [round(float(q), 4) for q in np.percentile(bs, [2.5, 97.5])],
        "separation_auc_decidable": table,
        "pps_at_0.8": {"constructed": sum(pps[n]["pps_constructed"] > 0.8 for n in names),
                       "published": [n for n in names if pps[n]["pps_published"] > 0.8]},
        "class_count_vs_ratio": {"n": len(dec), "rho": round(float(rho), 4), "p": round(float(p), 4)},
        "skewed_decidable": [r["dataset"] for r in dec if r["base_rate"] > 0.70],
        "undecided_shape": [(r["dataset"], r["n"], r["p"]) for r in rows
                            if r["dataset"] not in names and r["status"] == "ok"],
    }
    (ROOT / "outputs/phase70").mkdir(exist_ok=True)
    (ROOT / "outputs/phase70/suite_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
