#!/usr/bin/env python3
"""Phase 68: the two-panel results figure.

(a) Calibrated ratio R on the 40 decidable entries, published versus
    constructed label, with the warn and fail cuts.
(b) Power: share of runs returning `fail` against the variance the composite
    explains, k = 5, p = 30, three sample sizes (phase 63).
(c) Detection rate by leak recipe on the 30 hashed datasets, default rule
    against the composite (phase 67; the numbers of Table 2).

Run:  python scripts/phase68_results_figure.py
Writes paper/acm/figs/fig_results.pdf (and .png)
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "acm" / "figs"


def ratios():
    rows = json.loads((ROOT / "outputs/phase69/suite.json").read_text())["rows"]
    dec = [r for r in rows if r.get("published", {}).get("ratio") is not None]
    return (np.array([r["published"]["ratio"] for r in dec]),
            np.array([r["constructed"]["ratio"] for r in dec]))


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "font.family": "serif",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.4, 2.25),
                                  gridspec_kw={"width_ratios": [1, 1.1, 0.95]})

    pub, con = ratios()
    rng = np.random.default_rng(0)
    clip = lambda v: np.clip(v, -2.5, 2.5)
    for i, (vals, lab, mk) in enumerate(((pub, "published", "o"), (con, "constructed", "s"))):
        y = i + rng.uniform(-0.16, 0.16, len(vals))
        a.scatter(clip(vals), y, s=11, marker=mk, facecolors="none" if i == 0 else "0.25",
                  edgecolors="0.15", linewidths=0.6, label=lab)
    for x, ls in ((0.5, ":"), (0.75, "--")):
        a.axvline(x, color="0.35", ls=ls, lw=0.8)
    a.text(0.76, 1.42, "fail", fontsize=7, color="0.3")
    a.text(0.51, 1.42, "warn", fontsize=7, color="0.3", ha="right")
    a.set_yticks([0, 1]); a.set_yticklabels(["published", "constructed"])
    a.set_ylim(-0.5, 1.6); a.set_xlim(-2.6, 2.6)
    a.set_xlabel("calibrated ratio $R$ (clipped at $\\pm$2.5)")
    a.set_title("(a) 40 decidable entries", fontsize=8, loc="left")

    import pandas as pd
    rows = []
    for f in ("power_curve.json", "power_curve_fine.json"):
        path = ROOT / "outputs" / "phase63" / f
        if path.exists():
            rows += json.loads(path.read_text())["rows"]
    d = pd.DataFrame([r for r in rows if r["verdict"] != "na"])
    d["fail"] = d.verdict.eq("fail")
    grid = (d.groupby(["n", "p", "k", "sigma"]).agg(r2=("r2", "first"), fail=("fail", "mean"))
              .reset_index())
    styles = {500: ("o", ":"), 1000: ("s", "--"), 2000: ("^", "-")}
    for n, (mk, ls) in styles.items():
        g = grid[(grid.n == n) & (grid.p == 30) & (grid.k == 5) & (grid.r2 >= 0.5)].sort_values("r2")
        b.plot(g.r2, g.fail, marker=mk, ls=ls, color="0.15", ms=3.5, lw=0.9,
               mfc="white" if n == 500 else "0.15", label=f"$n={n:,}$".replace(",", "{,}"))
    b.set_xlim(1.01, 0.49)
    b.set_xticks([1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
    b.set_xlabel("variance the composite explains ($R^2$)")
    b.set_ylabel("share of runs that fail")
    b.set_title("(b) power, $k=5$, $p=30$", fontsize=8, loc="left")
    b.legend(frameon=False, fontsize=7, loc="upper right")
    b.set_ylim(-0.03, 1.03)

    fam = json.loads((ROOT / "outputs/phase67/sensitivity_specificity.json").read_text())["sealed_30"]
    recipes = [("equal", "unit $z$-sum"), ("weighted", "random $z$-sum"),
               ("narrow", "two columns"), ("quadratic", "squared $z$"),
               ("interaction", "pair products"), ("rank", "rank sum")]
    ys = np.arange(len(recipes))[::-1]
    h = 0.38
    for off, rule, face in ((h / 2, "default", "0.25"), (-h / 2, "composite", "white")):
        rates = [fam[rule][k]["sensitivity"]["rate"] for k, _ in recipes]
        c.barh(ys + off, rates, height=h, color=face, edgecolor="0.15", lw=0.6, label=rule)
    c.axhline(3.5, color="0.6", lw=0.6, ls=":")
    c.set_yticks(ys); c.set_yticklabels([lab for _, lab in recipes])
    c.set_xlim(0, 1.0); c.set_xticks([0, 0.5, 1.0])
    c.set_xlabel("constructed labels that fail")
    c.set_title("(c) hashed 30, by recipe", fontsize=8, loc="left")
    c.legend(frameon=False, fontsize=6.5, loc="center right", bbox_to_anchor=(1.07, 0.565), handlelength=1.0, handletextpad=0.4, borderaxespad=0.1)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(FIG / "fig_results.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_results.png", dpi=220, bbox_inches="tight")
    print(f"published n={len(pub)}  constructed n={len(con)}  wrote {FIG/'fig_results.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
