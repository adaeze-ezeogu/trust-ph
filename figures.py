"""Draw the figures in docs/ from results/results.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).parent
OUT = ROOT / "docs"
OUT.mkdir(exist_ok=True)
R = json.loads((ROOT / "results/results.json").read_text())
INK, MUTE, GRID, BLUE, ORANGE = "#191919", "#666666", "#e3e3e3", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTE,
                     "xtick.color": MUTE, "ytick.color": MUTE, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(f, n):
    f.savefig(OUT / n, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(f)


def architecture():
    f, ax = plt.subplots(figsize=(9, 5.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
    def box(x, y, w, h, t, s, fill="#ffffff", edge=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=edge, lw=1.3))
        ax.text(x + w / 2, y + h - 2.6, t, ha="center", va="center", weight="bold", fontsize=9.5)
        ax.text(x + w / 2, y + (h - 4) / 2, s, ha="center", va="center", fontsize=8.2, color=MUTE, linespacing=1.4)
    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=MUTE, lw=1.2))
    ax.add_patch(FancyBboxPatch((1, 1), 98, 60, boxstyle="round,pad=0,rounding_size=1.5", fc="#f5f8fc", ec="#9dc8f7", lw=1.2))
    ax.text(50, 58, "Component 5: secure workflow around every step", ha="center", weight="bold", fontsize=10)
    ax.text(50, 54.9, "role checks  |  keyed pseudonyms  |  hash-chained audit log  |  file integrity checks", ha="center", fontsize=8.4, color=MUTE)
    box(4, 34, 19, 16, "Source data", "Synthea CSV files\n(v0.1)\nDe-identified data\n(Phase 2)", edge=MUTE)
    box(29, 34, 19, 16, "Ingest", "drop identifiers\ncohort, predictors\nneed outcome")
    box(54, 34, 19, 16, "1. Need model", "two candidates\nselected on training\ndata, recalibrated")
    box(78, 34, 18, 16, "Held-out test", "20% of patients,\nnot used to train,\nselect or calibrate", edge=MUTE)
    box(4, 14, 28, 14, "2. Privacy-aware data", "synthetic copy scored for\nusefulness and disclosure risk,\nwith a leaky positive control")
    box(36, 14, 28, 14, "3. Tested explanations", "SHAP drivers, stability over\n20 refits, agreement with\nclinical direction")
    box(68, 14, 28, 14, "4. Subgroup audit", "accuracy, calibration and\nselection rate by sex, race,\nage and county size")
    box(20, 3.5, 60, 7.5, "One evaluation report", "eight release checks, all reported, pass or fail", fill="#cce3fd")
    arrow((23, 42), (29, 42)); arrow((48, 42), (54, 42)); arrow((73, 42), (78, 42))
    arrow((38.5, 34), (20, 28)); arrow((61, 34), (52, 28)); arrow((87, 34), (82, 28))
    for x in (24, 50, 76): arrow((x, 14), (x, 11))
    save(f, "fig1_architecture.png")


def calibration():
    d = R["calibration_deciles"]
    f, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, .32], [0, .32], color=MUTE, lw=1, ls=(0, (4, 3))); ax.text(.292, .306, "perfect\ncalibration", ha="right", color=MUTE, fontsize=8.5)
    ax.plot([x["predicted"] for x in d], [x["observed"] for x in d], "o-", color=BLUE, lw=2, ms=7, mec="white", mew=1.2)
    ax.set(xlim=(0, .32), ylim=(0, .32), xlabel="Mean predicted 3-year risk (by decile)", ylabel="Observed rate")
    t = [0, .1, .2, .3]; ax.set_xticks(t, [f"{v:.0%}" for v in t]); ax.set_yticks(t, [f"{v:.0%}" for v in t]); ax.grid(color=GRID, lw=.7); ax.set_axisbelow(True)
    save(f, "fig2_calibration.png")


def target():
    t = R["target_comparison"]
    f, ax = plt.subplots(figsize=(6.4, 2.1))
    v = [t["need_captured_by_cost_model"], t["need_captured_by_need_model"]]
    ax.barh(["Model predicting cost", "Model predicting need"], v, color=[ORANGE, BLUE], height=.5)
    for i, x in enumerate(v): ax.text(x + .004, i, f"{x:.1%}", va="center", weight="bold")
    ax.axvline(.1, color=MUTE, lw=1, ls=(0, (4, 3))); ax.text(.102, 1.42, "random selection: 10%", fontsize=8.5, color=MUTE, va="bottom")
    ax.set_xlim(0, .28); ax.set_xticks([0, .1, .2], ["0%", "10%", "20%"]); ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xlabel("Share of all future need found in the top 10% of patients")
    save(f, "fig3_need_vs_cost.png")


def subgroup():
    s = [x for x in R["subgroups"] if x["evaluable"]]
    names = {"F": "Women", "M": "Men", "black": "Black", "white": "White", "18-44": "Age 18-44", "45-64": "Age 45-64", "65+": "Age 65+",
             "50,000 or more": "County 50,000 or more", "under 50,000": "County under 50,000"}
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.7), sharey=True)
    for ax, k, c, lab in ((axs[0], "observed_expected", "oe_ci", "Observed / expected (1.0 = well calibrated)"), (axs[1], "auroc", "auroc_ci", "AUROC")):
        for i, x in enumerate(reversed(s)):
            bad = k == "observed_expected" and not .8 <= x[k] <= 1.25
            col = ORANGE if bad else BLUE
            ax.plot(x[c], [i, i], color=col, lw=2, solid_capstyle="round"); ax.plot(x[k], i, "D" if bad else "o", color=col, ms=8, mec="white", mew=1.2)
        ax.set_xlabel(lab); ax.grid(axis="x", color=GRID, lw=.7); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0, labelcolor=INK)
    axs[0].axvspan(.8, 1.25, color="#f0f0f0", zorder=0); axs[0].text(1.025, len(s) - .4, "accepted range", ha="center", fontsize=8.5, color=MUTE)
    axs[0].set_yticks(range(len(s)), [names[x["group"]] for x in reversed(s)]); axs[0].set_ylim(-.6, len(s) + .1)
    f.tight_layout(); save(f, "fig4_subgroups.png")


for fn in (architecture, calibration, target, subgroup): fn()
