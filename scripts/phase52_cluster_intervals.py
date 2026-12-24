"""Phase 52 -- uncertainty that respects the suite's redundancy.

The 71 benchmark entries are not 71 independent observations. Phase 47 found
five groups that share underlying data: breast_cancer/wdbc, the five mfeat
views, optdigits/optdigits-2 (and the optical-digit collection digits also
reduces), and the two robot sensor views. Intervals computed as though every
entry were independent are therefore too tight, which the paper admitted
without fixing.

This fixes it. Entries are assigned to clusters, one per underlying collection,
and the detection rate is resampled by cluster rather than by entry. A Wilson
interval on the number of distinct collections is reported alongside, so a
reader can see how much of the apparent precision came from counting the same
data more than once.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase52"
BOOT = 20000
SEED = 7


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return max(0.0, c - h), min(1.0, c + h)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    p30 = json.loads((ROOT / "outputs/phase30/wide_audit.json").read_text())["rows"]
    p36 = json.loads((ROOT / "outputs/phase36/wide_audit_v2.json").read_text())["rows"]
    prov = json.loads((ROOT / "outputs/phase47/label_provenance.json").read_text())

    # entry -> cluster id, one cluster per underlying collection
    cluster = {}
    for i, g in enumerate(prov["redundancy_groups"]):
        for m in g["members"]:
            cluster.setdefault(m, f"g{i}")
    # groups that share a member are the same collection (optdigits links two)
    changed = True
    while changed:
        changed = False
        for g in prov["redundancy_groups"]:
            ids = {cluster[m] for m in g["members"]}
            if len(ids) > 1:
                keep = sorted(ids)[0]
                for m, c in list(cluster.items()):
                    if c in ids:
                        cluster[m] = keep
                changed = True

    decidable = []
    for r in p30:
        if r["spread_honest"] != "skipped" and not r["inconclusive"]:
            decidable.append((r["dataset"], bool(r["spread_detects"])))
    for r in p36:
        if not r["inconclusive"]:
            decidable.append((r["dataset"], bool(r["cal_detects"])))

    names = [n for n, _ in decidable]
    hits = np.array([h for _, h in decidable], dtype=float)
    cl = [cluster.get(n, f"solo:{n}") for n in names]
    uniq = sorted(set(cl))
    idx = {c: [i for i, x in enumerate(cl) if x == c] for c in uniq}

    n_entries, k = len(names), int(hits.sum())
    n_clusters = len(uniq)
    lo_e, hi_e = wilson(k, n_entries)
    lo_c, hi_c = wilson(round(k * n_clusters / n_entries), n_clusters)

    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(BOOT):
        pick = rng.choice(uniq, size=n_clusters, replace=True)
        v = np.concatenate([hits[idx[c]] for c in pick])
        boot.append(v.mean())
    blo, bhi = np.percentile(boot, [2.5, 97.5])

    rep = {
        "decidable_entries": n_entries,
        "detections": k,
        "rate": round(k / n_entries, 4),
        "distinct_collections_among_decidable": n_clusters,
        "wilson_by_entry": [round(lo_e, 4), round(hi_e, 4)],
        "wilson_by_collection": [round(lo_c, 4), round(hi_c, 4)],
        "cluster_bootstrap_95": [round(float(blo), 4), round(float(bhi), 4)],
        "clustered_entries": {c: [names[i] for i in idx[c]]
                              for c in uniq if len(idx[c]) > 1},
        "note": ("Resampling by underlying collection rather than by entry. The "
                 "cluster bootstrap is the interval to quote, since entries that "
                 "share data cannot contribute independent evidence."),
        "bootstrap_draws": BOOT, "seed": SEED,
    }
    (OUT / "cluster_intervals.json").write_text(json.dumps(rep, indent=1))

    print(f"decidable entries              : {n_entries}")
    print(f"detections                     : {k}  ({k/n_entries:.3f})")
    print(f"distinct collections among them: {n_clusters}")
    print(f"Wilson, treating entries as independent : "
          f"[{lo_e:.3f}, {hi_e:.3f}]")
    print(f"cluster bootstrap (resample collections): "
          f"[{blo:.3f}, {bhi:.3f}]")
    print("\nentries sharing a collection:")
    for c, members in rep["clustered_entries"].items():
        print(f"  {c}: {', '.join(members)}")
    print(f"\nwrote {OUT / 'cluster_intervals.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
