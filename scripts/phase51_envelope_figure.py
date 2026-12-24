"""Phase 51 -- the operating-envelope figure.

Section 4.5 reports nine label families and their calibrated ratios in prose.
The point it is making is visual: constructed linear composites push the ratio
towards +1, irregular constructions push it sharply negative, and the honest
controls sit between. One chart carries that better than a sentence of numbers.

Reads outputs/phase40/detector_v2_validation.json. Nothing is recomputed.
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "phase40" / "detector_v2_validation.json"
DEST = [ROOT / "paper" / "figures" / "fig_envelope.png",
        ROOT / "paper" / "acm" / "figs" / "fig_envelope.png"]

PRETTY = {
    "honest_independent": "independent\nof $X$",
    "honest_linear": "linear\nin $X$",
    "honest_nonlinear": "nonlinear\nin $X$",
    "circular_linear": "equal\nweights",
    "circular_weighted": "random\nweights",
    "circular_noisy": "noisy\ncomposite",
    "circular_quadratic": "quadratic",
    "circular_interaction": "interaction",
    "circular_xor": "sign\nparity",
}
ORDER = ["honest_independent", "honest_nonlinear", "honest_linear",
         "circular_noisy", "circular_weighted", "circular_linear",
         "circular_xor", "circular_interaction", "circular_quadratic"]


def main() -> int:
    rows = {r["condition"]: r for r in json.loads(SRC.read_text())["rows"]}
    order = [c for c in ORDER if c in rows] + \
            [c for c in rows if c not in ORDER]
    vals = [rows[c]["mean_ratio"] for c in order]
    leaky = [rows[c]["leaky"] for c in order]
    labels = [PRETTY.get(c, c) for c in order]

    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    colours = ["#C0392B" if lk else "#2E86C1" for lk in leaky]
    bars = ax.bar(range(len(vals)), vals, color=colours, width=0.68)

    ax.axhline(0, color="0.35", lw=0.9)
    for y, st in ((0.75, "-"), (-0.75, "--")):
        ax.axhline(y, color="0.45", lw=0.9, ls=st)
    ax.text(len(vals) - 0.4, 0.80, "fail threshold $R>0.75$",
            ha="right", va="bottom", fontsize=8, color="0.3")
    ax.text(len(vals) - 0.4, -0.95, "mirror of the threshold, read only\n"
            "by the disabled two-sided rule",
            ha="right", va="top", fontsize=8, color="0.3")

    for b, v in zip(bars, vals):
        off = 0.18 if v >= 0 else -0.18
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("calibrated ratio $R$", fontsize=9.5)
    ax.set_ylim(min(vals) - 1.1, max(vals) + 1.0)
    ax.tick_params(axis="y", labelsize=8.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="0.9", lw=0.7)
    ax.set_axisbelow(True)

    handles = [plt.Rectangle((0, 0), 1, 1, color="#2E86C1"),
               plt.Rectangle((0, 0), 1, 1, color="#C0392B")]
    ax.legend(handles, ["honest control", "constructed leak"],
              fontsize=8.5, frameon=False, loc="lower left", ncol=2)

    fig.tight_layout()
    for d in DEST:
        d.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(d, dpi=200)
    plt.close(fig)
    print("wrote " + ", ".join(str(d.relative_to(ROOT)) for d in DEST))
    for c, v in zip(order, vals):
        print(f"  {c:24s}{v:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
