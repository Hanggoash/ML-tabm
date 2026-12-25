"""Plot the three paired RMSE examples and audit the California statistics."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_seed_effects import read_deltas

ROOT = Path(__file__).resolve().parents[1]
INK, BLUE, ORANGE = "#19364B", "#087997", "#C25123"
GRAY, GRID = "#465D6C", "#D5E1E7"


def base(ax, title):
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", pad=9, fontsize=13.5, weight="bold", color=INK)
    ax.tick_params(axis="both", length=0, pad=4, colors=GRAY)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.75, color=GRID)


def joint(ax):
    base(ax, "(a)  california")
    with (ROOT / "common9_15seeds/pairs.csv").open(encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["dataset"] == "california"]
    rows.sort(key=lambda r: int(r["seed"]))
    x, y = (np.array([float(row[k]) for row in rows]) for k in ("uniform", "weighted"))
    delta = read_deltas("california")
    np.testing.assert_allclose(x - y, delta)
    r = np.corrcoef(x, y)[0, 1]
    print(f"california RMSE {x.mean():.6f} -> {y.mean():.6f}, r={r:.6f}")
    print(f"paired mean={delta.mean():.6f}, sample SD={delta.std(ddof=1):.6f}")
    lim = (0.440, 0.448)
    ticks = np.arange(440, 449, 4) / 1000
    ax.set(xlim=lim, ylim=lim, xticks=ticks, yticks=ticks)
    ax.fill_between(lim, lim[0], lim, color="#E7F4F6", zorder=-1)
    ax.plot(lim, lim, ls=(0, (4, 3)), color=GRAY, lw=1.25)
    for mask, marker, color in [(delta > 0, "o", BLUE), (delta < 0, "^", ORANGE)]:
        ax.scatter(x[mask], y[mask], s=59, marker=marker, c=color, edgecolors="white",
                   linewidths=0.7, zorder=4)
    ax.text(0.03, 0.88, f"r = {r:.4f}", color=INK, fontsize=11, transform=ax.transAxes)
    ax.text(0.95, 0.09, f"{(delta > 0).sum()}/{len(x)}", color=BLUE, weight="bold",
            ha="right", fontsize=13, transform=ax.transAxes)
    ax.set_xlabel("Uniform RMSE", color=GRAY, labelpad=3)
    ax.set_ylabel("Weighted RMSE", color=GRAY, labelpad=3)


def sequence(ax, label, name, step):
    delta = read_deltas(name)
    base(ax, f"({label})  {name}")
    ax.axvspan(-0.5, 4.5, color="#EDF3F6", zorder=-1)
    ax.axvline(4.5, color=GRAY, lw=0.85, ls="--")
    ax.axhline(0, color=GRAY, lw=0.9)
    ax.set(xlim=(-0.5, 14.5), ylim=(-2.55 * step, 2.55 * step),
           xticks=[0, 2, 4, 6, 8, 10, 12, 14], yticks=[-2 * step, 0, 2 * step])
    ax.set_xlabel("Seed", color=GRAY, labelpad=3)
    ax.bar(range(len(delta)), delta, color=np.where(delta > 0, BLUE, ORANGE), width=0.71)
    for lo, hi in [(0, 5), (5, 15)]:
        mean = delta[lo:hi].mean()
        ax.hlines(mean, lo - 0.4, hi - 0.6, color=INK, lw=2.5)
        print(f"{name} seeds {lo}-{hi - 1}: {mean:+.6f}")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11.5, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(10.5, 2.75))
    joint(fig.add_axes([0.081, 0.232, 0.203, 0.593]))
    sequence(fig.add_axes([0.382, 0.232, 0.26, 0.593]), "b", "sberbank-housing", 0.003)
    sequence(fig.add_axes([0.729, 0.232, 0.263, 0.593]), "c", "house", 100)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "D-paired.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "D-paired.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
