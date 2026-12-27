"""Plot the audited common9 sensitivity data. Run from paper/ after analyze_sensitivity.py."""

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from analyze_sensitivity import D, GRID, cm, condition, require

INK, GRAY, GRIDLINE = "#19364B", "#465D6C", "#D5E1E7"
TEAL, RUST, BLUE = "#087977", "#B74E24", cm.MODEL_STYLE["tabm"][1]
LAM = GRID[50]
SIZE = [25, 50, 75]
LEFT = [condition(50, x) for x in LAM]
RIGHT = [condition(x, 0.05) for x in SIZE]


def save(fig, dest, name):
    for suffix in ("png", "pdf"):
        fig.savefig(dest / f"{name}.{suffix}", dpi=200, facecolor="white",
                    metadata={"CreationDate": None} if suffix == "pdf" else None)
    plt.close(fig)


def axis(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=5, colors=GRAY, labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.65, color=GRIDLINE)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.axhline(0, c=GRAY, lw=0.9)


def signed(x):
    if abs(x) < 0.0005:
        return "0.000"
    return f"{x:+.3f}".replace("-", "−")


def overview(data, dest, n):
    fig = plt.figure(figsize=(11.6, 5.25))
    g = fig.add_gridspec(2, 2, width_ratios=(0.95, 1.13), height_ratios=(3.0, 1.25),
                         left=0.079, right=0.975, bottom=0.21, top=0.77,
                         hspace=0.22, wspace=0.22)
    a, b, c = fig.add_subplot(g[0, 0]), fig.add_subplot(g[1, 0]), fig.add_subplot(g[:, 1])
    for ax in [a, b, c]:
        axis(ax)
    for x0, title, subtitle in [
        (0.076, "(a)  Regularization", "50% calibration  ·  weighted minus matched uniform"),
        (0.493, "(b)  Calibration share", "λ = 0.05  ·  change from full-validation TabM"),
    ]:
        fig.text(x0, 0.91, title, fontsize=15, weight="bold", color=INK)
        fig.text(x0, 0.856, subtitle, fontsize=10.5, color=GRAY)
    x = np.arange(len(LEFT))
    gains = np.array([float(data[k]["weighting_pp"]) for k in LEFT])
    members = [float(data[k]["effective_members"]) for k in LEFT]
    a.axvspan(1.75, 2.25, color="#EAF3FD", zorder=0)
    a.plot(x, gains, color=TEAL, lw=2, marker="D", ms=6)
    a.scatter([2], [gains[2]], c=BLUE, s=100, ec="white", lw=1, zorder=5)
    extent = max(float(np.max(np.abs(gains))), 0.025)
    a.set_ylim(min(0, min(gains)) - extent * 0.32, max(0, max(gains)) + extent * 0.40)
    a.set_ylabel("Gain (pp)", color=INK)
    for j, value in enumerate(gains):
        a.annotate(signed(value), (j, value), xytext=(0, 11 if value >= 0 else -16),
                   textcoords="offset points", ha="center", color=BLUE if j == 2 else INK,
                   fontsize=10.5, weight="bold")
    a.set_xticks([])
    b.grid(False)
    b.bar(x, members, width=0.49, color=[BLUE if j == 2 else "#98BBCC" for j in x])
    for j, v in enumerate(members):
        b.text(j, v + 1.6, f"{v:.1f}", color=INK, ha="center", fontsize=10)
    b.set_xticks(x, [f"{v:g}" for v in LAM])
    b.set_yticks([0, 16, 32])
    b.set_ylim(0, 43)
    b.set_ylabel("Effective\nmembers", color=INK, fontsize=10)
    b.set_xlabel("Regularization coefficient  λ", color=INK)
    for ax in [a, b]:
        ax.set_xlim(-0.5, 4.5)

    x = np.arange(len(SIZE))
    offsets = [-0.30, 0, 0.30]
    sets = [
        ("selection_pp", "Early stopping", RUST),
        ("weighting_pp", "Weighting", TEAL),
        ("total_pp", "Net", INK),
    ]
    series = np.array([[float(data[k][metric]) for k in RIGHT] for metric, _, _ in sets])
    extent = max(float(np.max(abs(series))), 0.025)
    c.set_ylim(min(0, series.min()) - extent * 0.30, max(0, series.max()) + extent * 0.53)
    for j, (_, text, color) in enumerate(sets):
        positions = x + offsets[j]
        c.bar(positions, series[j], width=0.24, color=color, label=text)
        for pos, val in zip(positions, series[j]):
            c.annotate(signed(val), (pos, val), ha="center", color=color,
                       fontsize=8.8, weight="bold" if j == 2 else "normal",
                       xytext=(0, 5 if val >= 0 else -12), textcoords="offset points")
    c.legend(ncol=3, loc="upper center", frameon=False, fontsize=9.5,
             handlelength=1, columnspacing=1.0, labelcolor=INK, handletextpad=0.4)
    c.set_ylabel("Change (pp)", color=INK)
    c.set_xticks(x, [f"{v}%" for v in SIZE])
    c.set_xlabel("Share of validation rows used for calibration", color=INK)
    c.set_xlim(-0.5, 2.5)
    fig.text(0.076, 0.048, f"9 datasets × {n} seeds   /   pp = change in relative improvement over MLP"
             "   /   positive values indicate improvement", fontsize=10, color=GRAY)
    save(fig, dest, "D-sensitivity")


def tasks(data, dest, n):
    # Common, symmetric color limits for both halves. Values are never clipped in text.
    left = np.array([[float(data[name, k]["weighting_pp"]) for k in LEFT]
                     for name in cm.COMMON_9])
    right = np.array([[float(data[name, k]["total_pp"]) for k in RIGHT]
                      for name in cm.COMMON_9])
    vmax = max(0.05, float(np.max(np.abs(np.column_stack([left, right])))))
    pal = LinearSegmentedColormap.from_list("paired", [RUST, "#F8FAFC", TEAL])
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 6.15), gridspec_kw={"width_ratios": [5, 3]})
    fig.subplots_adjust(left=0.19, right=0.972, top=0.792, bottom=0.155, wspace=0.072)
    for index, (ax, mat, title, subtitle, ticks) in enumerate([
        (axes[0], left, "(a)  Weighting effect", "Same checkpoint at 50% calibration",
         [f"λ = {v:g}" for v in LAM]),
        (axes[1], right, "(b)  Net effect", "Full-validation TabM as reference",
         [f"{v}%" for v in SIZE]),
    ]):
        x0 = ax.get_position().x0
        fig.text(x0, 0.925, title, color=INK, fontsize=14.5, weight="bold")
        fig.text(x0, 0.878, subtitle, color=GRAY, fontsize=10.5)
        ax.imshow(mat, vmin=-vmax, vmax=vmax, cmap=pal, aspect="auto")
        ax.set_xticks(range(len(ticks)), ticks, color=INK, fontsize=10.5)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(cm.COMMON_9)), cm.COMMON_9 if not index else [""] * len(cm.COMMON_9),
                      fontsize=11, color=INK)
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        for i, j in np.ndindex(mat.shape):
            val = mat[i, j]
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="white", lw=1.5))
            ax.text(j, i, signed(val), ha="center", va="center", fontsize=10.5,
                    color="white" if abs(val) > vmax * 0.65 else INK)
    fig.text(0.19, 0.085, f"9 datasets × {n} seeds   /   change in relative improvement over MLP (pp)"
             "   /   λ = 0.05 in panel (b)", color=GRAY, fontsize=10)
    fig.text(0.19, 0.039, "Positive", color=TEAL, fontsize=10, weight="bold")
    fig.text(0.26, 0.039, "Negative", color=RUST, fontsize=10, weight="bold")
    fig.text(0.337, 0.039, "Cells are rounded to 0.001 pp. Both panels use the same color scale.",
             color=GRAY, fontsize=10)
    save(fig, dest, "D-sensitivity-tasks")


def plot(source, dest, n=15):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 11})
    with (source / "overall.csv").open() as f:
        rows = {r["condition"]: r for r in csv.DictReader(f)}
    with (source / "by_dataset.csv").open() as f:
        detail = {(r["dataset"], r["condition"]): r for r in csv.DictReader(f)}
    require(len(rows) == 11 and len(detail) == 99, "Missing conditions")
    require(all(int(r["n_seeds"]) == n for r in [*rows.values(), *detail.values()]), "Seed count")
    overview(rows, dest, n)
    tasks(detail, dest, n)


if __name__ == "__main__":
    plot(D / "sensitivity", D / "figures")
