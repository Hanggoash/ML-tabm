"""Summarize D's paired OpenML pilot. Run from paper/ with Python 3.11+."""

import argparse
import json
import math
import sys
import tomllib
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

PAPER = Path(__file__).resolve().parents[3] / "paper"
sys.path.insert(0, str(PAPER / "tools"))
import course_metrics as cm

SEEDS = [11, 29, 47]
CLASSIFICATION = ["adult", "bank", "electricity", "magic"]
REGRESSION = ["california", "cpu-act", "diamonds", "house16h"]


def load_pairs(root, dataset):
    folder = root / dataset
    if not (folder / "DONE").is_file():
        raise ValueError(f"Incomplete run: {dataset}")
    path = folder / "report.json"
    report = json.loads(path.read_text())
    config = tomllib.loads((folder / "config.toml").read_text())
    (model,) = report["results"]
    data = report["data"]
    settings = report["settings"]
    metric = "accuracy" if dataset in CLASSIFICATION else "rmse"
    if (
        data["dataset"] != dataset
        or config["dataset"] != dataset
        or data["metric"] != metric
        or model["model"] != "tabm"
        or config["tabm"]["k"] != 8
        or config["seeds"] != SEEDS
        or settings["seeds"] != SEEDS
        or [r["seed"] for r in model["runs"]] != SEEDS
    ):
        raise ValueError(f"Inconsistent settings or missing seed: {dataset}")
    pairs, heads = [], []
    for r in model["runs"]:
        weights = r["head_weights"]
        if (
            len(weights) != 8
            or min(weights) < 0
            or not math.isclose(sum(weights), 1)
            or not all(math.isfinite(r[key]) for key in ["test_score", "weighted_test_score"])
        ):
            raise ValueError(f"Invalid predictions or weights: {dataset}, {r['seed']}")
        # val records the shared checkpoint selection score, before calibration.
        common = {
            "dataset": dataset,
            "split": dataset,
            "seed": r["seed"],
            "metric": metric,
            "val": r["selection_score"],
            "test_r2": None,
            "test_roc_auc": None,
            "time_s": None,
            "n_parameters": r["parameters"],
            "gpu": settings["cuda_gpu"],
            "path": path.as_posix(),
        }
        pairs.append(
            (
                cm.Run(model="tabm", test=r["test_score"], **common),
                cm.Run(model="tabm-weighted", test=r["weighted_test_score"], **common),
            )
        )
        for i, (w, score) in enumerate(zip(weights, r["head_scores"], strict=True)):
            heads.append(
                {
                    "dataset": dataset,
                    "seed": r["seed"],
                    "member": i,
                    "weight": w,
                    "test_score": score,
                    "best_on_selection": i == r["best_validation_head"],
                }
            )
    return pairs, heads


def plot(changes, out):
    """Cell colors encode direction only. RMSE units differ between datasets."""
    fig = plt.figure(figsize=(10.6, 7.1))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 10.6), ylim=(0, 7.1))
    ax.axis("off")
    ink = "#172f49"

    def label(x, y, s, size=11, color=ink, bold=False, align="left"):
        ax.text(
            x,
            y,
            s,
            va="center",
            ha=align,
            color=color,
            fontsize=size,
            weight="bold" if bold else "normal",
        )

    label(0.44, 6.67, "TabM   /   Post-training weighting", 20, bold=True)
    label(
        0.44,
        6.24,
        "OpenML pilot    •    8 datasets    /    3 seeds    /    8 frozen members per run",
        11,
        "#48647a",
    )
    for top, names, title in [
        (5.63, CLASSIFICATION, "Accuracy gain (pp)"),
        (3.02, REGRESSION, "RMSE reduction"),
    ]:
        label(0.44, top, title, 12, bold=True)
        for i, seed in enumerate(SEEDS):
            label(4.08 + 2.34 * i, top, f"Seed {seed}", 11, bold=True, align="center")
        for j, name in enumerate(names):
            y = top - 0.49 * (j + 1)
            label(0.44, y, name)
            for i, value in enumerate(changes[name]):
                x = 4.08 + 2.34 * i
                bg, fg = (
                    ("#dbf3ee", "#006850")
                    if value > 0
                    else (("#fce8dc", "#9e410c") if value < 0 else ("#eff2f6", ink))
                )
                ax.add_patch(Rectangle((x - 1.14, y - 0.218), 2.28, 0.436, color=bg, lw=0))
                label(x, y, f"{value:+.4f}" if value else "0.0000", 11, fg, align="center")
    label(
        0.44,
        0.52,
        "Positive values favor weighting. Accuracy is in percentage points. RMSE uses each target’s units.",
        10,
        "#48647a",
    )
    for suffix in ["pdf", "png"]:
        fig.savefig(
            out / f"openml_seed_deltas.{suffix}",
            dpi=180,
            metadata={"CreationDate": None} if suffix == "pdf" else None,
        )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("exp/course/D/openml-pilot"))
    parser.add_argument("--out-dir", type=Path, default=Path("../results/D/openml_pilot"))
    args = parser.parse_args()
    runs, heads, summary, changes = [], [], [], {}
    for name in CLASSIFICATION + REGRESSION:
        pairs, records = load_pairs(args.root, name)
        heads.extend(records)
        runs.extend(asdict(run) for pair in pairs for run in pair)
        changes[name] = [
            (b.score - a.score) * (100 if name in CLASSIFICATION else 1) for a, b in pairs
        ]
        base, weighted = map(list, zip(*pairs))
        for group in (base, weighted):
            mean, std = cm.mean_std([r.test for r in group])
            summary.append(
                {
                    "model": group[0].model,
                    "dataset": name,
                    "metric": group[0].metric,
                    "n_splits": 1,
                    "n_seeds": len(group),
                    "test_mean": f"{mean:.4f}",
                    "test_std": f"{std:.4f}",
                    "strict_win": int(cm.strictly_better(group, base)),
                    "strict_loss": int(cm.strictly_better(base, group)),
                }
            )
    for filename, rows in [("runs", runs), ("summary", summary), ("members", heads)]:
        cm.write_csv(args.out_dir / f"{filename}.csv", rows)
    figures = args.out_dir.parent / "figures"
    figures.mkdir(exist_ok=True)
    plot(changes, figures)


if __name__ == "__main__":
    main()
