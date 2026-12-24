#!/usr/bin/env python3
"""Phase 31: does localisation actually find the leak, and does removal fix it?

Detection without a remedy is half a contribution. The screen tells a
practitioner a benchmark is circular; it does not tell them which columns to
drop, and dropping the wrong ones costs real signal. This measures whether
the localiser recovers the constituent features and whether removing them
restores honest behaviour.

The evaluation is possible only because the circular labels here are planted:
circular_label() records exactly which columns it used, so precision and
recall against that set are ground truth, not an estimate.

Three rules, each of which costs us:

  planted set is hidden   The localiser sees X and y. It is never told k, nor
                          which columns were used; k is chosen by its own knee
                          rule.

  honest control          The same procedure runs on each benchmark's real
                          label. Removal there should NOT be triggered, and we
                          report what the localiser would have destroyed if a
                          practitioner ran it anyway.

  removal must be         A spread that survives removal is a failure, not a
  verified                partial success, and is reported as one.

Run:  python scripts/phase31_localize_mitigate.py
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
from leakguard import LeakGuard, SPREAD_FAIL, SPREAD_WARN          # noqa: E402
from phase19_leakguard_external import circular_label, datasets    # noqa: E402

OUT = ROOT / "outputs" / "phase31"
SEED = 42


def get(res, name):
    for r in res:
        if r.name == name:
            return r
    return None


def localise_and_fix(X, y, planted=None):
    """Run the screen, then localise and remove. Returns a row of results."""
    lg = LeakGuard(X, y, seeds=(SEED,))
    lg.model_family_spread()
    spread = get(lg.results, "model_family_spread")
    fired = spread.verdict in ("fail", "warn")

    row = {"fired": bool(fired),
           "spread_before": spread.numbers["spread_linear_minus_flexible"]}

    lg.localize_leak()
    loc = get(lg.results, "localize_leak")
    suspects = loc.numbers["suspects"]
    row["k_chosen"] = loc.numbers["k"]
    row["suspects"] = suspects

    if planted is not None:
        pset, sset = set(planted), set(suspects)
        hit = pset & sset
        row["n_planted"] = len(pset)
        row["recall"] = round(len(hit) / max(len(pset), 1), 4)
        row["precision"] = round(len(hit) / max(len(sset), 1), 4)
        # recall at the planted size, which removes the knee rule from the
        # question and asks only whether the ranking is right
        topk = [c for c, _ in
                [(d["feature"], d["importance"]) for d in loc.numbers["ranking"]]][:len(pset)]
        row["recall_at_n_planted"] = round(len(pset & set(topk)) / max(len(pset), 1), 4)

    lg.remove_leak(suspects)
    rem = get(lg.results, "remove_leak")
    if rem.verdict == "skipped":
        row["spread_after"] = None
        row["fixed"] = None
    else:
        row["spread_after"] = rem.numbers["spread_after"]
        row["fixed"] = bool(rem.numbers["spread_after"] <= SPREAD_WARN)
    return row


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"{'dataset':<20}{'recall':>8}{'prec':>7}{'R@n':>7}"
          f"{'before':>9}{'after':>9}  {'fixed':>6}   {'honest fires':>12}")
    print("-" * 88)

    for name, (X, y_honest, note) in datasets().items():
        X = X.reset_index(drop=True)
        y_honest = pd.Series(y_honest).reset_index(drop=True)
        y_circ, planted = circular_label(X)
        if y_circ is None:
            print(f"{name:<20}  circular label not constructible; skipped")
            continue
        y_circ = y_circ.reset_index(drop=True)

        try:
            c = localise_and_fix(X, y_circ, planted=planted)
            h = localise_and_fix(X, y_honest, planted=None)
        except Exception as exc:                                   # noqa: BLE001
            print(f"{name:<20}  FAILED {type(exc).__name__}: {exc}")
            continue

        rows.append({"dataset": name, "n": int(len(X)), "p": int(X.shape[1]),
                     "planted": list(planted), "circular": c, "honest": h})
        aft = "n/a" if c["spread_after"] is None else f"{c['spread_after']:+.4f}"
        print(f"{name:<20}{c.get('recall',0):>8.2f}{c.get('precision',0):>7.2f}"
              f"{c.get('recall_at_n_planted',0):>7.2f}"
              f"{c['spread_before']:>+9.4f}{aft:>9}  "
              f"{str(c['fixed']):>6}   {str(h['fired']):>12}", flush=True)

    n = len(rows)
    fired = [r for r in rows if r["circular"]["fired"]]
    print("\n" + "=" * 88)
    if fired:
        print(f"  benchmarks where the screen fired : {len(fired)}/{n}")
        print(f"  mean recall of planted features   : "
              f"{np.mean([r['circular']['recall'] for r in fired]):.3f}")
        print(f"  mean recall @ n_planted           : "
              f"{np.mean([r['circular']['recall_at_n_planted'] for r in fired]):.3f}")
        print(f"  mean precision                    : "
              f"{np.mean([r['circular']['precision'] for r in fired]):.3f}")
        fx = [r for r in fired if r["circular"]["fixed"] is True]
        print(f"  removal restored honest spread    : {len(fx)}/{len(fired)}")
    fp = [r["dataset"] for r in rows if r["honest"]["fired"]]
    print(f"  screen fired on the HONEST label  : {len(fp)}/{n} {fp}")

    payload = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
               "n_datasets": n,
               "note": "planted columns are ground truth from circular_label(); "
                       "the localiser never sees them, nor k",
               "rows": rows}
    (OUT / "localize_mitigate.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {(OUT / 'localize_mitigate.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
