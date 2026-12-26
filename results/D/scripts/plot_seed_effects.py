"""Reproduce the two RMSE panels in the report from the paired test scores."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read_deltas(dataset):
    with (ROOT / "common9_15seeds/pairs.csv").open(encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["dataset"] == dataset]
    rows.sort(key=lambda r: int(r["seed"]))
    if [int(r["seed"]) for r in rows] != list(range(15)):
        raise ValueError(f"{dataset}: expected exactly one pair for each seed 0–14")
    if any(r["metric"] != "rmse" for r in rows):
        raise ValueError(f"{dataset}: expected RMSE")
    values = np.array([float(r["score_delta"]) for r in rows])
    np.testing.assert_allclose(
        values, [float(r["uniform"]) - float(r["weighted"]) for r in rows],
        rtol=0, atol=1e-10, equal_nan=False,
    )
    return values


def panel(ax, name, step):
    values = read_deltas(name)
    ax.set_title(name, loc="left", fontsize=13, weight="bold", pad=15, color="#1a3550")
    ax.axvspan(-0.5, 4.5, color="#ebf2f9", zorder=-1)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce3e9", lw=0.65)
    colors = ["#257de0" if x > 0 else "#b85527" for x in values]
    ax.bar(range(15), values, color=colors, width=0.68)
    ax.axhline(0, lw=0.85, color="#536678")
    ax.axvline(4.5, c="#6d829a", ls="--", lw=0.8)
    ax.set_xlim(-0.5, 14.5)
    ax.set_xticks(range(15))
    ax.set_yticks(np.arange(-2, 3) * step)
    ax.set_ylim(-2.5 * step, 2.5 * step)
    ax.tick_params(axis="both", length=0, pad=5, colors="#35475c")
    ax.spines[:].set_visible(False)
    for start, stop in [(0, 5), (5, 15)]:
        mean = values[start:stop].mean()
        print(f"{name} seeds {start}-{stop - 1}: {mean:+.6f}")
        ax.hlines(mean, start - 0.43, stop - 0.57, color="#152b41", lw=2.2, zorder=4)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.15))
    fig.subplots_adjust(left=0.082, right=0.99, top=0.78, bottom=0.16, wspace=0.22)
    panel(axes[0], "sberbank-housing", 0.003)
    panel(axes[1], "house", 100)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "D-seeds.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "D-seeds.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
