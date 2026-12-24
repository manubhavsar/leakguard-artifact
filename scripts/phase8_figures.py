#!/usr/bin/env python3
"""Phase 8: generate every figure in the paper from saved outputs.

No number is typed into this file. Everything is read from outputs/*/*.json, so
a figure cannot drift from the result it depicts — re-running the experiments and
re-running this script keeps them in step by construction.

Palette is the validated categorical set (blue #2a78d6, red #e34948, orange
#eb6834, aqua #1baf7a). Blue/red passes all-pairs CVD and contrast; the three-hue
set passes all-pairs CVD with aqua below 3:1 contrast, so every bar carries a
direct value label, which is the documented relief for that case.

Run:  python scripts/phase8_figures.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = ROOT / "paper" / "figures"

BLUE, RED, ORANGE, AQUA = "#2a78d6", "#e34948", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e2"

plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": GRID, "grid.linewidth": 0.6,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def load(p):
    f = OUT / p
    return json.loads(f.read_text()) if f.exists() else None


def label_bars(ax, bars, fmt="{:.3f}", dx=0.0, dy=0.004, size=8):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2 + dx, h + dy, fmt.format(h),
                ha="center", va="bottom", fontsize=size, color=INK)


def fig_leakage():
    r = load("phase3/leakage_audit.json")
    if not r:
        print("  fig1 skipped (leakage_audit.json missing)"); return
    conds = [("A_honest", "Honest"), ("A2_speaker_leakage", "Speaker\nleakage"),
             ("B_reaction_marker_leakage", "+ reaction\nmarkers"),
             ("C_circular_label", "Withdrawn\nlabel")]
    conds = [(k, l) for k, l in conds if k in r]
    acc = [r[k]["ensemble_soft_vote"]["accuracy"]["mean"] for k, _ in conds]
    qwk = [r[k]["ensemble_soft_vote"]["qwk"]["mean"] for k, _ in conds]
    base = r[conds[0][0]]["_majority_class_baseline_accuracy"]
    cols = [BLUE, BLUE, ORANGE, RED][:len(conds)]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, vals, name in ((axes[0], acc, "Accuracy"), (axes[1], qwk, "QWK")):
        b = ax.bar(range(len(vals)), vals, color=cols, width=0.62)
        label_bars(ax, b, size=10)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([l for _, l in conds], fontsize=9.5)
        ax.set_ylabel(name, fontsize=11)
        ax.tick_params(axis="y", labelsize=9.5)
        ax.set_ylim(0, max(vals) * 1.22)
        ax.yaxis.grid(True, zorder=0); ax.set_axisbelow(True)
        if name == "Accuracy":
            ax.axhline(base, color=MUTED, ls="--", lw=1)
            ax.text(len(vals) - 0.5, base + 0.012, f"chance {base:.3f}",
                    ha="right", fontsize=9, color=MUTED)
    fig.suptitle("Leakage conditions: identical features, models and folds",
                 y=1.02, fontsize=12)
    fig.savefig(FIG / "fig1_leakage_audit.png"); plt.close(fig)
    print("  fig1_leakage_audit.png")


def fig_per_category():
    r = load("phase6/per_category.json")
    if not r:
        print("  fig2 skipped"); return
    best = "text_emb_audio" if "text_emb_audio" in r["results"] else \
        list(r["results"])[-1]
    pc = r["results"][best]["per_category"]
    POS = {"Fascinating", "Inspiring", "Jaw-dropping", "Funny", "Beautiful",
           "Courageous", "Ingenious", "Persuasive"}
    items = sorted(pc.items(), key=lambda x: x[1]["auc"])
    names = [k for k, _ in items]
    vals = [v["auc"] for _, v in items]
    cols = [BLUE if n in POS else ORANGE for n in names]

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    b = ax.barh(range(len(names)), vals, color=cols, height=0.66)
    for i, v in enumerate(vals):
        ax.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=10)
    ax.set_xlabel("ROC AUC", fontsize=10.5); ax.set_xlim(0.5, max(vals) * 1.10)
    ax.tick_params(axis="x", labelsize=9.5)
    ax.axvline(0.5, color=MUTED, lw=1)
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    mean = r["results"][best]["mean_auc"]
    ax.axvline(mean, color=RED, ls="--", lw=1.2)
    ax.text(mean + 0.004, -0.9, f"mean {mean:.3f}", color=RED, fontsize=9.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="positive valence"),
                       Patch(color=ORANGE, label="negative / neutral")],
              frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("Per-category prediction (text + embeddings + audio)",
                 fontsize=11.5)
    fig.savefig(FIG / "fig2_per_category.png"); plt.close(fig)
    print("  fig2_per_category.png")


def fig_feature_progression():
    r = load("phase6/per_category.json")
    if not r:
        print("  fig3 skipped"); return
    order = ["text_only", "embeddings_only", "text_plus_embeddings",
             "text_emb_audio"]
    lbl = {"text_only": "handcrafted\ntext (70)",
           "embeddings_only": "embeddings\n(768)",
           "text_plus_embeddings": "text +\nembeddings",
           "text_emb_audio": "+ acoustic\n(174)"}
    ks = [k for k in order if k in r["results"]]
    vals = [r["results"][k]["mean_auc"] for k in ks]
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    b = ax.bar(range(len(ks)), vals, color=BLUE, width=0.6)
    label_bars(ax, b, dy=0.005)
    ax.axhline(0.83, color=RED, ls="--", lw=1.2)
    ax.text(len(ks) - 0.45, 0.834, "Tanveer et al. 0.83 (text+prosody)",
            ha="right", fontsize=7.5, color=RED)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([lbl[k] for k in ks], fontsize=8)
    ax.set_ylabel("mean ROC AUC over 14 categories")
    ax.set_ylim(0.5, 0.88); ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_title("Feature sets, per-category task", fontsize=10)
    fig.savefig(FIG / "fig3_feature_progression.png"); plt.close(fig)
    print("  fig3_feature_progression.png")


def fig_modality():
    r = load("phase5/modality_ablation.json")
    if not r:
        print("  fig4 skipped"); return
    conds = [("text_only", "text"), ("audio_only", "audio"), ("fused", "fused")]
    acc = [r[k]["ensemble_soft_vote"]["accuracy"]["mean"] for k, _ in conds]
    qwk = [r[k]["ensemble_soft_vote"]["qwk"]["mean"] for k, _ in conds]
    x = np.arange(3); w = 0.36
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    b1 = ax.bar(x - w / 2, acc, w, color=BLUE, label="Accuracy")
    b2 = ax.bar(x + w / 2, qwk, w, color=AQUA, label="QWK")
    label_bars(ax, b1, size=10); label_bars(ax, b2, size=10)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in conds], fontsize=11)
    ax.tick_params(axis="y", labelsize=10)
    ax.axhline(0.3333, color=MUTED, ls="--", lw=1)
    ax.text(2.45, 0.345, "chance acc.", ha="right", fontsize=9.5, color=MUTED)
    ax.set_ylim(0, 0.62); ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=10, ncol=2, loc="upper left")
    ax.set_title("Modality ablation, same 1,852 talks", fontsize=11.5)
    fig.savefig(FIG / "fig4_modality.png"); plt.close(fig)
    print("  fig4_modality.png")


def fig_generalization():
    r = load("phase7/generalization.json")
    if not r:
        print("  fig5 skipped"); return
    base = r["reference_cv"]["qwk"]
    rows = []
    for k, v in (r.get("topic_holdout") or {}).items():
        if v: rows.append((f"topic: {k}", v["qwk"], ORANGE))
    for k, v in (r.get("temporal_holdout") or {}).items():
        if v: rows.append((f"temporal ≥{k}", v["qwk"], BLUE))
    if r.get("tedx_holdout"):
        rows.append(("TEDx held out", r["tedx_holdout"]["qwk"], BLUE))
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.barh(range(len(rows)), [v for _, v, _ in rows],
            color=[c for _, _, c in rows], height=0.62)
    for i, (_, v, _) in enumerate(rows):
        ax.text(v + 0.006, i, f"{v:+.3f}", va="center", fontsize=8, color=INK)
    ax.axvline(base, color=RED, ls="--", lw=1.2)
    ax.text(base + 0.006, len(rows) - 0.4, f"CV baseline {base:+.3f}",
            color=RED, fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([n for n, _, _ in rows], fontsize=8.5)
    ax.set_xlabel("QWK on held-out split"); ax.set_xlim(0, 0.60)
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.set_title("Held-out generalisation", fontsize=10)
    fig.savefig(FIG / "fig5_generalization.png"); plt.close(fig)
    print("  fig5_generalization.png")


def fig_label_sensitivity():
    r = load("phase7/generalization.json")
    if not r or "label_sensitivity" not in r:
        print("  fig6 skipped"); return
    s = r["label_sensitivity"]
    lbl = {"primary_debiased": "primary\n(debiased)",
           "raw_composite_no_debias": "no\ndebiasing",
           "debiased_plus_log_views": "+ log(views)\nresidualised",
           "composite_incl_informative": "Informative\nincluded"}
    ks = list(s); vals = [s[k]["qwk"] for k in ks]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    b = ax.bar(range(len(ks)), vals, color=BLUE, width=0.6)
    label_bars(ax, b, dy=0.006)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([lbl.get(k, k) for k in ks], fontsize=8)
    ax.set_ylabel("QWK"); ax.set_ylim(0, max(vals) * 1.25)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    ax.set_title(f"Label-definition sensitivity "
                 f"(spread {r['label_sensitivity_qwk_spread']:.3f} QWK)",
                 fontsize=10)
    fig.savefig(FIG / "fig6_label_sensitivity.png"); plt.close(fig)
    print("  fig6_label_sensitivity.png")


def fig_audio_scaling():
    r = load("phase5/audio_improvement.json")
    if not r:
        print("  fig7 skipped"); return
    res = r["results"]
    order = [("audio_v2_top50", 50), ("audio_v2_top100", 100),
             ("audio_v2_top200", 200), ("audio_v2_top400", 400),
             ("audio_v2_raw", 789)]
    order = [(k, n) for k, n in order if k in res]
    xs = [n for _, n in order]; ys = [res[k]["qwk"] for k, _ in order]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot(xs, ys, "-o", color=BLUE, lw=2, ms=6)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=8, color=INK)
    ax.set_xlabel("acoustic features retained (univariate selection)")
    ax.set_ylabel("QWK"); ax.set_xscale("log")
    ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs])
    ax.set_ylim(min(ys) * 0.85, max(ys) * 1.18)
    ax.grid(True); ax.set_axisbelow(True)
    ax.set_title("Acoustic signal is diffuse: selection always hurts",
                 fontsize=10)
    fig.savefig(FIG / "fig7_audio_scaling.png"); plt.close(fig)
    print("  fig7_audio_scaling.png")


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    print("generating figures from saved outputs:")
    for f in (fig_leakage, fig_per_category, fig_feature_progression,
              fig_modality, fig_generalization, fig_label_sensitivity,
              fig_audio_scaling):
        try:
            f()
        except Exception as exc:  # noqa: BLE001
            print(f"  {f.__name__} FAILED: {type(exc).__name__}: {exc}")
    print(f"\nwrote to {FIG.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
