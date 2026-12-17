"""
Regenerate docs/images/ from the aggregate numbers in results/ (no farm-level
data needed) plus one synthetic farm for the harvest-logic illustration.

    python scripts/make_figures.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eucalyptus_age.synthetic import _farm_series, month_list  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "docs", "images")
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, INK2 = "#191919", "#666666"
CLS = ["Young", "Mature", "Old"]
CLS_COL = dict(zip(CLS, (BLUE, ORANGE, AQUA)))

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": INK})


def load(name):
    with open(os.path.join(ROOT, "results", name)) as f:
        return json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def confusion(cms):
    keys = [("original_gammas/v14", "v14 multi-window"), ("original_gammas/v15", "v15 seasonal"),
            ("original_gammas/blend", "Blend v14+v15 (production)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (k, title) in zip(axes, keys):
        cm = np.array(cms[k]["cm"])
        rec = cm / cm.sum(1, keepdims=True)
        ax.imshow(rec, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]}\n{rec[i, j]:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if rec[i, j] > 0.55 else INK)
        ax.set_xticks(range(3), CLS)
        ax.set_yticks(range(3), CLS)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{title}\nholdout acc {cms[k]['accuracy']:.1%} · balanced {cms[k]['balanced']:.1%}",
                     fontsize=10)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Holdout confusion matrices (311 farms, row-normalised recall)", color=INK, fontweight="bold")
    save(fig, "confusion_matrices.png")


def evolution():
    rows = [("Sub-annual bins (4 bins)", 58.0, GREY), ("Episode-based backward scan (5 cls)", 63.3, GREY),
            ("v13 auto-planting (5 cls)", 64.0, GREY), ("Cascade 4-class", 67.8, GREY),
            ("Flat 4-class", 68.0, GREY), ("v14-allseasons (23 windows)", 67.8, GREY),
            ("v15-seasonal", 68.2, GREY), ("v3 static Dec-2025 window", 71.4, GREY),
            ("v14-multiwindow", 71.7, GREY), ("Blend v14+v15 (production)", 73.3, BLUE)]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
    for i, (_, v, _) in enumerate(rows):
        ax.text(v + 0.4, i, f"{v:.1f}%", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 82)
    ax.set_xlabel("Holdout accuracy (%) — multi-class tasks")
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    ax.set_title("What moved the needle (3-class unless noted)", loc="left")
    save(fig, "model_evolution.png")


def gamma_tradeoff(m):
    g = m["gamma_tradeoff"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    labels = ["tuned γ\n(v14 3.5 / v15 2.0)", "delivery γ_m = 5.0"]
    for ax, vals, title, fmt in (
        (axes[0], [g["holdout_blend_accuracy_gamma_m_tuned"], g["holdout_blend_accuracy_gamma_m_5"]],
         "Holdout accuracy (labelled farms)", "{:.1%}"),
        (axes[1], [g["region_A_13690_farms_mature_share"]["tuned_gammas"],
                   g["region_A_13690_farms_mature_share"]["gamma_m_5"]],
         "Mature share, 13,690 unlabelled farms", "{:.1%}")):
        ax.bar(labels, vals, color=[GREY, ORANGE], width=0.5)
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.02, fmt.format(v), ha="center", color=INK)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    fig.suptitle("Gamma boost trade-off: −4.2 pt holdout for a Mature share closer to field priors",
                 color=INK, fontweight="bold", fontsize=10)
    save(fig, "gamma_tradeoff.png")


def harvest_logic():
    rng = np.random.default_rng(11)
    months = month_list()
    s = _farm_series(rng, months, 3.2, harvested_recently=True)
    t = np.arange(len(months))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, key, col, ref, title in (
        (axes[0], "NDVI", "#008a17", np.mean(s["NDVI"][-18:-3]), "NDVI crash > 8 units vs prior 15 months"),
        (axes[1], "BSI", ORANGE, np.median(s["BSI"]), "BSI > 2 units above series median")):
        ax.axvspan(len(t) - 3.5, len(t) - 0.5, color="#ec4647", alpha=0.12, label="last 3 months")
        ax.plot(t, s[key], color=col, lw=2, label=key)
        ax.axhline(ref, color=GREY, ls="--", lw=1, label="reference")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("month (0 = oldest, 83 = inference month)")
        ax.set_ylabel(f"{key} (stored scale)")
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Harvest flag = both conditions in the last 3 months (synthetic farm, illustration)",
                 color=INK, fontweight="bold", fontsize=10)
    save(fig, "harvest_logic.png")


def regional(m):
    reg = m["bulk_inference"]["mature_share_gamma_m_5"]
    n = m["bulk_inference"]["farms_processed"]
    names = [f"Region A\n{n['region_A']:,} farms", f"Region B\n{n['region_B']:,} farms",
             f"Region C\n{n['region_C']:,} farms"]
    vals = [reg["region_A"], reg["region_B"], reg["region_C"]]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(names, vals, color=ORANGE, width=0.5)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.005, f"{v:.1%}", ha="center", color=INK)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title("Predicted Mature (1–2 yr) share by region — delivery model", fontsize=10, loc="left")
    save(fig, "regional_mature_share.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    m = load("metrics.json")
    confusion(load("holdout_confusion_matrices.json"))
    evolution()
    gamma_tradeoff(m)
    harvest_logic()
    regional(m)
