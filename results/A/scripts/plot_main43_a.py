"""Plot paired main43 gains and ranks from the frozen audit tables."""

import csv
from pathlib import Path
import sys

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / "results/A"
sys.path.insert(0, str(ROOT / "paper/tools"))
from course_metrics import MODEL_STYLE

MODELS = ("tabm-mini-piecewiselinear", "tabm", "mlp-piecewiselinear", "mlp")
INK = "#213043"


def main():
    with (A / "records/acceptance/ranks_vs_paper.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = {row["model"]: row for row in csv.DictReader(stream) if row["scope"] == "main43"}
    if set(rows) != set(MODELS) or any(
        (row["n_models"], row["n_datasets"]) != ("4", "43") for row in rows.values()
    ):
        raise ValueError("Expected the four main43 models")

    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = Figure(figsize=(9.4, 4.1), facecolor="white")
    FigureCanvasAgg(fig)
    gains, ranks = fig.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [1.18, 1]})
    fig.subplots_adjust(left=0.15, top=0.70, bottom=0.25, right=0.96, wspace=0.21)
    fig.text(0.055, 0.92, "TabM baseline reproduction", color=INK, fontsize=20, weight="bold")
    fig.text(
        0.055, 0.855, "43 datasets  ·  83 splits  ·  15 seeds per split (0–14)",
        color="#42546a", fontsize=10.5,
    )
    for axis, original_col, ours_col, title, lower, upper, step, decimals in (
        (gains, "official_gain_pct", "gain_pct", "Relative gain over MLP (%)", -0.35, 3.65, 1, 2),
        (ranks, "official_rank", "ours_rank", "Mean rank (lower is better)", 0.8, 3.5, 0.5, 1),
    ):
        for y, model in enumerate(MODELS):
            _, color, marker = MODEL_STYLE[model]
            original, ours = (float(rows[model][col]) for col in (original_col, ours_col))
            axis.plot([original, ours], [y + 0.13, y - 0.13], color=color, alpha=0.55, lw=1)
            axis.scatter(ours, y - 0.13, marker=marker, color=color, s=46, zorder=3)
            axis.scatter(
                original, y + 0.13, marker=marker, facecolors="white", edgecolors=color,
                s=42, linewidths=1.35, zorder=3,
            )
            axis.annotate(
                f"{ours:.{decimals}f} / {original:.{decimals}f}", (max(ours, original), y),
                xytext=(8, 0), textcoords="offset points", ha="left", va="center",
                fontsize=8.5, color=INK,
            )
        axis.set(xlim=(lower, upper), ylim=(3.55, -0.55))
        axis.set_title(title, loc="left", fontsize=11, color=INK, pad=10, weight="bold")
        axis.xaxis.set_major_locator(MultipleLocator(step))
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e4e9ef", lw=0.8)
        axis.tick_params(length=0, colors=INK)
        for spine in axis.spines.values():
            spine.set_visible(False)

    gains.set_yticks(range(len(MODELS)), [MODEL_STYLE[model][0] for model in MODELS])
    ranks.tick_params(labelleft=False)
    fig.text(
        0.055, 0.115, "Filled  Reproduction     Hollow  Authors’ results on the same splits and seeds",
        color=INK, fontsize=9.5,
    )
    fig.text(
        0.055, 0.058,
        "Source: author reports and the course audit. Ranks are computed within these four models.",
        color="#42546a", fontsize=8.5,
    )
    output = A / "presentation/figures"
    output.mkdir(exist_ok=True)
    fig.savefig(output / "main43_baseline.png", dpi=240)
    fig.savefig(output / "main43_baseline.pdf")


if __name__ == "__main__":
    main()
