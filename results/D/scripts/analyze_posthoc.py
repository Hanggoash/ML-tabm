"""Check the paired D experiment and compare with A's published runs from paper/."""

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    import tomllib
except ImportError:
    import tomli as tomllib

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "paper/tools"))
import course_metrics as cm

ROOT = Path("exp/course/D/posthoc")
OUTPUT = Path("../results/D")
A_REV = "2631e607b778dc00866099c2bcd92e9986297dfa"
A_BLOB = "224530d96f0140e8661075152ecadcb481e5f310"


def load_reference(path, names, count):
    raw = path.read_bytes()
    if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != A_BLOB:
        raise ValueError(f"Expected results/A/common9/runs.csv from A at {A_REV}")
    reference = {}
    for row in csv.DictReader(raw.decode("utf-8-sig").splitlines()):
        model, name, seed = row["model"], row["dataset"], int(row["seed"])
        if model not in ("mlp", "tabm") or name not in names or seed >= count:
            continue
        for key in ("val", "test", "test_r2", "test_roc_auc", "time_s"):
            row[key] = float(row[key]) if row[key] else None
        row["n_parameters"] = int(row["n_parameters"])
        row["seed"] = seed
        row["path"] = f"A@{A_REV[:8]}/results/A/common9/runs.csv"
        key = model, name, seed
        if key in reference:
            raise ValueError(f"Duplicate A run {key}")
        reference[key] = cm.Run(**row)
    return reference


def load_pair(name, seed):
    base = ROOT / name
    expected = tomllib.loads((base / "0-evaluation" / f"{seed}.toml").read_text())
    if (
        not expected["course_d_weighting"]
        or expected["seed"] != seed
        or expected["data"]["path"] != f"data/{name}"
    ):
        raise ValueError(f"Unexpected config for {name}/{seed}")
    reports, runs = [], []
    for agg, folder in [("uniform", "0-evaluation"), ("weighted", "0-weighted-evaluation")]:
        p = base / folder / str(seed) / "report.json"
        if not p.with_name("DONE").is_file():
            raise ValueError(f"Incomplete: {p}")
        rep = json.loads(p.read_text())
        if rep["config"] != expected or rep["course_d"]["aggregation"] != agg:
            raise ValueError(f"Mismatched report {p}")
        run = cm.load_run("tabm-" + agg, p)
        if not (math.isfinite(run.test) and math.isfinite(run.val)):
            raise ValueError(f"Non-finite score: {p}")
        reports.append(rep)
        runs.append(run)
    a, b = reports
    if any(a[k] != b[k] for k in ("best_step", "n_parameters", "gpus", "epoch_size")):
        raise ValueError(f"Unmatched checkpoints for {name}/{seed}")
    info = b["course_d"]
    for key in ("split_sha256", "split_seed", "n_selection", "n_calibration", "penalty"):
        if a["course_d"][key] != info[key]:
            raise ValueError(f"Unmatched {key} for {name}/{seed}")
    w = np.asarray(info["weights"])
    if (
        len(w) != expected["model"]["k"]
        or np.min(w) < 0
        or abs(w.sum() - 1) > 1e-8
        or not np.isfinite(w).all()
    ):
        raise ValueError(f"Invalid weights for {name}/{seed}")
    u, v = runs
    pair = {
        "dataset": name,
        "seed": seed,
        "metric": u.metric,
        "uniform": u.test,
        "weighted": v.test,
        "score_delta": v.score - u.score,
        "best_step": a["best_step"],
        "n_selection": info["n_selection"],
        "n_calibration": info["n_calibration"],
        "effective_members": float(1 / (w @ w)),
        "max_weight": float(w.max()),
        "split_sha256": info["split_sha256"],
    }
    return runs, pair, {"dataset": name, "seed": seed, **{f"w{i}": x for i, x in enumerate(w)}}


def format_delta(value):
    return f"{value:+.2e}" if 0 < abs(value) < 0.00005 else f"{value:+.4f}"


def draw(names, count, paired, path):
    fig, axes = plt.subplots(len(names), 1, figsize=(10.5, 1.0 * len(names) + 1.8), squeeze=False)
    fig.subplots_adjust(
        left=0.25,
        right=0.80,
        top=1 - 1.05 / fig.get_figheight(),
        bottom=0.60 / fig.get_figheight(),
        hspace=0.85,
    )
    navy = "#163451"
    fig.text(
        0.045,
        1 - 0.39 / fig.get_figheight(),
        "TabM   /   Does post-training weighting help?",
        fontsize=17,
        weight="bold",
        color=navy,
    )
    fig.text(
        0.045,
        1 - 0.71 / fig.get_figheight(),
        f"{len(names)} datasets   •   {count} seeds each   •   32 members   |   Each dot is one seed. The diamond marks the mean.",
        fontsize=10,
        color="#445c72",
    )
    for ax, name in zip(axes[:, 0], names):
        rows = [r for r in paired if r["dataset"] == name]
        metric = rows[0]["metric"]
        multiplier = 100 if metric == "accuracy" else 1
        values = np.array([r["score_delta"] * multiplier for r in rows])
        extent = max(abs(values).max() * 1.14, 1e-6)
        ax.axvspan(0, extent, color="#ebf7f4")
        ax.axvline(0, lw=1, color="#728393")
        ax.scatter(
            values,
            np.linspace(-0.28, 0.28, len(values)),
            s=28,
            c=[cm.MODEL_STYLE["tabm"][1] if v >= 0 else "#bf5836" for v in values],
            zorder=3,
        )
        ax.scatter(values.mean(), 0, marker="D", s=60, color=navy, edgecolor="white", zorder=4)
        ax.set(xlim=(-extent, extent), ylim=(-0.50, 0.50), yticks=[])
        ax.set_xticks(
            [-extent * 0.8, 0, extent * 0.8], [f"{-extent * 0.8:.3g}", "0", f"{extent * 0.8:.3g}"]
        )
        ax.tick_params(length=0, labelsize=8, colors="#536679")
        ax.spines[:].set_visible(False)
        ax.text(-0.375, 0.65, name, transform=ax.transAxes, fontsize=11, color=navy, weight="bold")
        ax.text(
            -0.375,
            0.16,
            {"rmse": "RMSE reduction", "accuracy": "Accuracy gain (pp)", "roc-auc": "ROC-AUC gain"}[
                metric
            ],
            transform=ax.transAxes,
            fontsize=9,
            color="#536679",
        )
        ax.text(
            1.07,
            0.60,
            format_delta(values.mean()),
            transform=ax.transAxes,
            fontsize=11,
            weight="bold",
            color=navy,
        )
        ax.text(
            1.07,
            0.11,
            f"{sum(values > 0)}/{count} positive",
            transform=ax.transAxes,
            fontsize=9,
            color="#536679",
        )
    fig.text(
        0.045,
        0.12 / fig.get_figheight(),
        "Right of zero favors weighting. Each row has its own scale. Accuracy differences are in percentage points.",
        fontsize=9,
        color="#445c72",
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    for ext in ("pdf", "png"):
        fig.savefig(
            path.with_suffix("." + ext),
            dpi=170,
            metadata={"CreationDate": None} if ext == "pdf" else None,
        )
    plt.close(fig)


def markdown(out, tag, names, count, summary, comparisons, pairs):
    stats = {(r["dataset"], r["model"]): r for r in summary}

    def cell(name, model):
        r = stats[name, model]
        return f"{r['test_mean']:.4f} ± {r['test_std']:.4f}"

    lines = [
        f"# D · 训练后加权与等权平均（{len(names)} 个数据集，各 {count} 个种子）",
        "",
        f"同一检查点的预测只计算一次，分别做等权和加权聚合。种子为 0–{count - 1}。表内给出各数据集的均值和样本标准差。",
        "",
    ]
    if len(names) < 9:
        lines += [
            "本表覆盖 common9 的七个公开数据集，缺 sberbank-housing 和 ecom-offers。未计算九个数据集的总体成绩。",
            "",
        ]
    lines += [
        "## 同一检查点的配对比较",
        "",
        "准确率差为加权减等权，单位为百分点。回归差为等权 RMSE 减加权 RMSE，单位随任务变化。ROC-AUC 差取加权减等权。正数均表示加权有收益。最后一列使用仓库第 7.2 节的均值与标准差判据，不代表显著性检验。",
        "",
        "| 数据集 | 指标 | 等权 | 加权 | 平均差 | 改善 / 持平 / 下降 | 组内判定 |",
        "| :-- | :-- | --: | --: | --: | --: | :-- |",
    ]
    for c in comparisons:
        n = c["dataset"]
        metric = {"accuracy": "准确率", "rmse": "RMSE", "roc-auc": "ROC-AUC"}[c["metric"]]
        value = c["score_delta_mean"]
        change = f"{100 * value:+.4f} 个百分点" if metric == "准确率" else format_delta(value)
        verdict = (
            "加权更好" if c["strict_win"] else "等权更好" if c["strict_loss"] else "没有明显差异"
        )
        lines.append(
            f"| {n} | {metric} | {cell(n, 'tabm-uniform')} | {cell(n, 'tabm-weighted')} | {change} | {c['positive']} / {c['tied']} / {c['negative']} | {verdict} |"
        )
    lines += [
        "",
        f"![逐种子配对差值](../figures/{tag}.png)",
        "",
        "图中每行单独设置横轴范围。一个点对应一个种子，菱形为均值。靠右的点表示加权更好。",
        "",
        "## 与 A 的基线对齐",
        "",
        f"[A 的实验记录](https://github.com/Hanggoash/ML-tabm/blob/{A_REV}/results/A/common9/runs.csv) 使用 RTX 4090 D 和完整验证集早停。D 使用 RTX 4090 并保留一半验证样本用于校准。两组使用相同的数据集、模型配置和种子。A 与 D 的差值包含早停划分等因素，归因于加权的比较只看上表。",
        "",
        "| 数据集 | A · MLP | A · TabM | D · 等权 | D · 加权 |",
        "| :-- | --: | --: | --: | --: |",
    ]
    for n in names:
        lines.append(
            "| "
            + n
            + " | "
            + " | ".join(cell(n, m) for m in ("mlp", "tabm", "tabm-uniform", "tabm-weighted"))
            + " |"
        )
    lines += [
        "",
        "## 权重集中程度",
        "",
        "有效子模型数按 $1/\\sum_j w_j^2$ 计算。32 个子模型完全等权时为 32，权重集中在一个子模型时为 1。该量只描述权重分布，推理时仍要计算全部子模型。",
        "",
        "| 数据集 | 校准样本数 | 平均有效子模型数 | 平均最大权重 |",
        "| :-- | --: | --: | --: |",
    ]
    for n in names:
        sub = [r for r in pairs if r["dataset"] == n]
        eff, peak = [
            cm.mean_std([r[key] for r in sub])[0] for key in ("effective_members", "max_weight")
        ]
        lines.append(f"| {n} | {sub[0]['n_calibration']} | {eff:.2f} | {peak:.4f} |")
    lines += [
        "",
        "## 数据来源",
        "",
        "- [逐种子配对](pairs.csv)和[子模型权重](weights.csv)由 D 的两份报告生成。配对表中的差值保留原始单位，准确率转为百分点时需乘 100。",
        "- [配对判定](comparison.csv)以 D 的等权结果为对照。[四模型成绩](summary.csv)沿用公共脚本口径，以 A 的 MLP 为基准，回归相对提升用 R²。",
        "- [全部成绩](runs.csv)按来源保留记录。两种聚合共享训练，训练时间只记在等权行。",
        f"- [矢量图](../figures/{tag}.pdf)可用于报告。复核命令和划分说明见[日志](../LOG.md)。",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-runs", type=Path, required=True)
    parser.add_argument("--seeds", type=int, choices=(5, 15), default=15)
    parser.add_argument(
        "--public-only", action="store_true", help="Explicitly select seven non-TabReD tasks"
    )
    args = parser.parse_args()
    names = [n for n in cm.COMMON_9 if not args.public_only or n not in cm.TABRED]
    count = args.seeds
    tag = ("public7" if args.public_only else "common9") + f"_{count}seeds"
    out = OUTPUT / tag
    a = load_reference(args.a_runs, names, count)
    runs, summary, pairs, weights, comparisons = [], [], [], [], []
    for name in names:
        groups = {k: [] for k in ["mlp", "tabm", "tabm-uniform", "tabm-weighted"]}
        splits = set()
        for i in range(count):
            (u, w), pair, ws = load_pair(name, i)
            if u.n_parameters != a["tabm", name, i].n_parameters:
                raise ValueError(f"Parameter count differs from A on {name}/{i}")
            for run in [a["mlp", name, i], a["tabm", name, i], u, w]:
                if (run.split, run.seed, run.metric) != (u.split, i, u.metric):
                    raise ValueError(f"Invalid A/D mapping: {name}/{i}")
                groups[run.model].append(run)
                runs.append(asdict(run))
            splits.add(pair["split_sha256"])
            pairs.append(pair)
            weights.append(ws)
        if len(splits) != 1:
            raise ValueError(f"Calibration split changed across seeds on {name}")
        ranks = cm.compute_ranks(
            {m: cm.mean_std([r.score for r in rs]) for m, rs in groups.items()}
        )
        for m, rs in groups.items():
            mean, sd = cm.mean_std([r.test for r in rs])
            summary.append(
                {
                    "model": m,
                    "dataset": name,
                    "metric": rs[0].metric,
                    "n_splits": 1,
                    "n_seeds": count,
                    "test_mean": mean,
                    "test_std": sd,
                    "improvement_pct": cm.relative_improvement(rs, groups["mlp"]),
                    "strict_win": int(cm.strictly_better(rs, groups["mlp"])),
                    "strict_loss": int(cm.strictly_better(groups["mlp"], rs)),
                    "rank": ranks[m],
                }
            )
        base, weighted = groups["tabm-uniform"], groups["tabm-weighted"]
        changes = [r["score_delta"] for r in pairs if r["dataset"] == name]
        mu, sd = cm.mean_std(changes)
        comparisons.append(
            {
                "dataset": name,
                "metric": base[0].metric,
                "n_seeds": count,
                "score_delta_mean": mu,
                "score_delta_std": sd,
                "positive": sum(x > 0 for x in changes),
                "tied": sum(x == 0 for x in changes),
                "negative": sum(x < 0 for x in changes),
                "strict_win": int(cm.strictly_better(weighted, base)),
                "strict_loss": int(cm.strictly_better(base, weighted)),
            }
        )
    for file, rows in [
        ("runs", runs),
        ("summary", summary),
        ("pairs", pairs),
        ("weights", weights),
        ("comparison", comparisons),
    ]:
        cm.write_csv(out / (file + ".csv"), rows)
    markdown(out, tag, names, count, summary, comparisons, pairs)
    draw(names, count, pairs, OUTPUT / "figures" / tag)
    for c in comparisons:
        print(
            c["dataset"], c["positive"], c["tied"], c["negative"], c["strict_win"], c["strict_loss"]
        )


if __name__ == "__main__":
    main()
