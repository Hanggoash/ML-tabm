"""Rebuild the 2026-12-24 acceptance tables from the read-only final A export."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path

from gbdt_execution_a import report_matches
from gbdt_worker_a import decode_nulls

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / "results/A"
sys.path.insert(0, str(ROOT / "paper/tools"))
import course_metrics as cm

ARCHIVE_SHA = "415e5be100e4967a5a3675f31bfe5d470616abadbe3032584f992d98faa43b58"
LABEL = {
    "MLP": "mlp",
    "TabM": "tabm",
    "MLP†": "mlp-piecewiselinear",
    "TabM†mini": "tabm-mini-piecewiselinear",
    "XGBoost": "xgboost",
    "LightGBM": "lightgbm",
    "CatBoost": "catboost",
}
DL, TREES = list(LABEL.values())[:4], list(LABEL.values())[4:]
STAGES = ["0-evaluation", "0-ensemble-5"]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def paper_tables(pdf):
    # Each line starts with the two English columns, followed by the translation.
    text = subprocess.check_output(["pdftotext", "-layout", "-f", "26", str(pdf), "-"]).decode()
    tables, headings = {}, []
    for line in text.splitlines():
        if match := re.search(r"Table (18|19|20):", line):
            table = int(match[1])
        if "↑" in line or "↓" in line:
            headings = [
                s[:-1].strip().replace(" ", "_")
                for s in re.split(r"\s{2,}", line.strip())
                if s.endswith(("↑", "↓"))
            ][:2]
        label = line.strip().split(" ", 1)[0]
        if label not in LABEL:
            continue
        values = re.findall(
            re.escape(label) + r"\s+([\d.]+)\s*±\s*([\d.]+|nan)"
            r"(?:\s+([\d.]+)\s*±\s*([\d.]+|nan))?",
            line,
        )
        require(len(headings) == 2 and len(values) >= 2, line)
        for d, cells in zip(headings, values):
            for i in range(1 if LABEL[label] in TREES else 2):
                tables[i, LABEL[label], d] = (table, *map(float, cells[2 * i : 2 * i + 2]))
    require(len(tables) == 46 * 11, len(tables))
    return tables


def unpack(archive, tmp):
    require(hashlib.sha256(archive.read_bytes()).hexdigest() == ARCHIVE_SHA, "Wrong freeze")
    with tarfile.open(archive, "r:gz") as tar:
        for item in tar:
            if item.isfile() and item.name.startswith(
                (
                    "paper/exp/course/A/",
                    "results/A/main43",
                    "results/A/experiment_manifest.csv",
                    "results/A/gbdt_manifest.csv",
                    "results/A/gbdt_unfinished_at_gpu_cutoff.csv",
                    "results/A/progress_results.csv",
                )
            ):
                tar.extract(item, tmp, filter="data")


def audit(tmp):
    rows = []
    for name in ["experiment_manifest.csv", "gbdt_manifest.csv"]:
        current = read(A / name)
        require(current == read(tmp / "results/A" / name), name)
        rows.extend(current)
    missing = {
        (r["model"], r["dataset_split"]): set(map(int, r["unfinished_seeds"].split(",")))
        for r in read(tmp / "results/A/gbdt_unfinished_at_gpu_cutoff.csv")
    }
    progress = {
        (r["model"], r["dataset_split"]): r for r in read(tmp / "results/A/progress_results.csv")
    }
    coverage, splits, completed = [], defaultdict(set), defaultdict(lambda: defaultdict(set))
    tree_results = []
    for row in rows:
        m, split = row["model"], row["dataset_split"]
        d = cm.dataset_name(Path(split).name)
        source = ROOT / row["source_config"]
        config = tmp / row["config"]
        require(hashlib.sha256(source.read_bytes()).hexdigest() == row["source_sha256"], source)
        base = decode_nulls(tomllib.loads(config.read_text()))
        if m in TREES:
            expected = json.loads((source.parent / "0/report.json").read_text())["config"]
            expected["data"].update(path=row["data_directory"], cache=False)
            for key, value in json.loads(row["runtime_changes"]).items():
                if key.startswith("model."):
                    expected["model"][key.split(".")[1]] = value.split()[0]
        else:
            expected = dict(tomllib.loads(source.read_text()), head_selection=False)
        require(expected == base, config)
        if m == "mlp":
            splits[d].add(split)
        seeds = set(range(15)) - missing.pop((m, split), set())
        require(len(seeds) == int(progress[m, split]["n_seeds_completed"]), split)
        devices = Counter()
        metrics = []
        for i, stage in enumerate(STAGES[: 1 if m in TREES else 2]):
            folder = config.parent.with_name(stage)
            wanted = set(range(3)) if i else seeds
            for file in ["report.json", "DONE"]:
                require({int(p.parent.name) for p in folder.glob("*/" + file)} == wanted, folder)
            scores = []
            for seed in sorted(wanted):
                p = folder / str(seed) / "report.json"
                report = json.loads(p.read_text())
                cfg = report["config"]
                require(cfg["data"]["path"] == row["data_directory"], p)
                if i:
                    require(cfg["seeds"] == list(range(seed * 5, seed * 5 + 5)), p)
                else:
                    require(report_matches(report, dict(base, seed=seed), m), p)
                    execution = report.get("execution", {})
                    require(
                        execution.get("source_sha256", row["source_sha256"])
                        == row["source_sha256"],
                        p,
                    )
                    devices[execution.get("device", "cpu" if m in TREES else "gpu")] += 1
                run = cm.load_run(m, p)
                require(
                    run.dataset == d and run.seed == seed and math.isfinite(run.relative_base), p
                )
                for part in ("val", "test"):
                    values = report["metrics"][part]
                    require(
                        all(
                            math.isfinite(values[k])
                            for k in ("score", run.metric, "r2", "roc-auc")
                            if k in values
                        ),
                        p,
                    )
                scores.append(values["score"])
                if not i and m in TREES:
                    metrics.append(run)
            key = "mean_five_model_ensemble_test_score" if i else "mean_test_score"
            require(
                math.isclose(
                    statistics.mean(scores), float(progress[m, split][key]), abs_tol=1e-12
                ),
                folder,
            )
        full = len(seeds) == 15
        coverage.append(
            dict(
                model=m,
                dataset=d,
                split=split,
                seeds=len(seeds),
                complete=full,
                cpu=devices["cpu"],
                gpu=devices["gpu"],
                ensembles=0 if m in TREES else 3,
                source_config=row["source_config"],
            )
        )
        if full and m in TREES:
            completed[m][d].add(split)
            refs = []
            for side, path in [("ours", config), ("authors", source)]:
                link = tmp / side / m / split / STAGES[0]
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(path.parent, target_is_directory=True)
            for seed in range(15):
                p = source.parent / str(seed) / "report.json"
                require(p.with_name("DONE").is_file(), p)
                ref = cm.load_run(m, p)
                require(
                    ref.split == metrics[seed].split
                    and ref.metric == metrics[seed].metric
                    and json.loads(p.read_text())["config"]["seed"] == seed,
                    p,
                )
                refs.append(ref)
            tree_results.append(
                dict(
                    model=m,
                    split=split,
                    dataset=d,
                    metric=metrics[0].metric,
                    **differences(
                        *cm.mean_std([r.test for r in metrics]),
                        *cm.mean_std([r.test for r in refs]),
                    ),
                )
            )
    require(not missing and len(coverage) == len(progress) == 578, "manifest coverage")
    full_sets = {m: {d for d in splits if completed[m][d] == splits[d]} for m in TREES}
    for r in tree_results:
        r["all_splits_complete"] = r["dataset"] in full_sets[r["model"]]
    return coverage, tree_results, full_sets


def differences(mean, sd, ref, ref_sd):
    delta = mean - ref
    return dict(
        ours=mean,
        ours_sd=sd,
        official=ref,
        official_sd=ref_sd,
        delta=delta,
        abs_delta_in_sd=abs(delta) / ref_sd if ref_sd else (math.inf if delta else 0),
        over_one_sd=abs(delta) > ref_sd,
    )


def compare(tmp, models, datasets, i, official):
    root = ROOT / "paper/exp" if official else tmp / "paper/exp/course/A"
    tree_root = tmp / ("authors" if official else "ours")
    specs = [f"{m}={root if m in DL else tree_root}/{m}@{STAGES[i]}" for m in models]
    fallback = [f"{DL[3]}={root}/tabm-mini@{STAGES[i]}"] if DL[3] in models else []
    return cm.compare(specs, "mlp", datasets, 15, fallback)


def supplement(singles, out):
    """Figure 11 metric switch and Table 3 counts, using the same 43 datasets."""
    auc, parameters = [], []
    for side, groups in singles.items():
        for d in sorted({d for m, d in groups}):
            transformed = {}
            for m in DL:
                runs = groups[m, d]
                parameters.append(
                    dict(
                        side=side,
                        model=m,
                        dataset=d,
                        mean_parameters=statistics.mean(r.n_parameters for r in runs),
                    )
                )
                if d == "otto":
                    continue
                if runs[0].metric == "rmse":
                    transformed[m] = runs
                else:
                    require(all(r.test_roc_auc is not None for r in runs), d)
                    transformed[m] = [
                        replace(r, metric="roc-auc", test=r.test_roc_auc) for r in runs
                    ]
            if transformed:
                ranks = cm.compute_ranks(
                    {m: cm.mean_std([r.score for r in runs]) for m, runs in transformed.items()}
                )
                for m, runs in transformed.items():
                    auc.append(
                        dict(
                            side=side,
                            model=m,
                            dataset=d,
                            metric=runs[0].metric,
                            rank=ranks[m],
                            gain_pct=cm.relative_improvement(runs, transformed["mlp"]),
                        )
                    )
    cm.write_csv(out / "figure11.csv", auc)
    cm.write_csv(out / "parameters.csv", parameters)


def evaluate(tmp, tables, out):
    coverage, trees, complete = audit(tmp)
    common = set.intersection(*complete.values())
    print("Complete datasets", {m: len(s) for m, s in complete.items()}, sorted(common))
    require(set(cm.COMMON_9) <= common, common)
    scopes = [
        ("main43", DL, "main43", 0),
        ("main43-ensemble5", DL, "main43", 1),
        ("common9", DL + TREES, "common9", 0),
        ("shared10", DL + TREES, ",".join(sorted(common)), 0),
    ]
    scopes += [(m, ["mlp", "tabm", m], ",".join(sorted(s)), 0) for m, s in complete.items()]
    detail, overall, params, gains = [], [], [], []
    singles, pairs = {}, []
    for scope, models, datasets, i in scopes:
        ours, authors = [compare(tmp, models, datasets, i, ref) for ref in (False, True)]
        runs, summary, totals = ours
        raw, official, author_totals = authors
        require(
            [(r.model, r.split, r.seed, r.metric) for r in runs]
            == [(r.model, r.split, r.seed, r.metric) for r in raw],
            scope,
        )
        if scope == "shared10" or scope in TREES:
            for side, group in [("ours", runs), ("official", raw)]:
                by_dataset = defaultdict(list)
                for r in group:
                    by_dataset[r.model, r.dataset].append(r)
                for d in sorted({r.dataset for r in group}):
                    for tree in TREES if scope == "shared10" else [scope]:
                        for m in ("tabm", DL[3]) if scope == "shared10" else ("tabm",):
                            left, right = by_dataset[m, d], by_dataset[tree, d]
                            require(len(left) == len(right) > 0, (d, tree))
                            pairs.append(
                                dict(
                                    scope=scope,
                                    side=side,
                                    model=m,
                                    tree=tree,
                                    dataset=d,
                                    win=int(cm.strictly_better(left, right)),
                                    loss=int(cm.strictly_better(right, left)),
                                )
                            )
        if scope.startswith("main43"):
            stage = tmp / "results/A" / scope
            for name, result in [("summary", summary), ("overall", totals)]:
                original = read(stage / (name + ".csv"))
                for old, new in zip(original, result, strict=True):
                    for key, val in new.items():
                        require(
                            (
                                math.isclose(float(old[key]), val, rel_tol=1e-14)
                                if isinstance(val, float)
                                else old[key] == str(val)
                            ),
                            (stage, key),
                        )
            portable = [dict(asdict(r), path=str(Path(r.path).relative_to(tmp))) for r in runs]
            cm.write_csv(out / scope / "runs.csv", portable)
            cm.write_csv(out / scope / "summary.csv", summary)
            cm.write_csv(out / scope / "overall.csv", totals)
            for side, group in [("ours", runs), ("official", raw)]:
                by_dataset = defaultdict(list)
                for r in group:
                    by_dataset[r.model, r.dataset].append(r)
                if not i:
                    singles[side] = by_dataset
                for (m, d), group_runs in by_dataset.items():
                    gains.append(
                        dict(
                            stage=scope,
                            side=side,
                            model=m,
                            dataset=d,
                            split_type="domain" if d in cm.TABRED else "random",
                            gain_vs_single_mlp=cm.relative_improvement(
                                group_runs, singles[side]["mlp", d]
                            ),
                        )
                    )
            if not i:
                for a, b in zip(runs, raw):
                    if a.n_parameters != b.n_parameters:
                        params.append(
                            dict(
                                model=a.model,
                                split=a.split,
                                seed=a.seed,
                                ours=a.n_parameters,
                                official=b.n_parameters,
                            )
                        )
        paper_ranks = {}
        for d in {r["dataset"] for r in summary}:
            scores = {}
            for r in summary:
                if r["dataset"] == d:
                    m = r["model"]
                    _, avg, sd = tables[i, m, d]
                    # Integer units avoid binary floating-point errors at exact ties.
                    scores[m] = (
                        round(avg * 10000) * (-1 if r["metric"] == "rmse" else 1),
                        round(sd * 10000),
                    )
            paper_ranks[d] = cm.compute_ranks(scores)
        for a, b in zip(summary, official):
            m, d = a["model"], a["dataset"]
            table, avg, sd = tables[i, m, d]
            scale = 10000 if d == "house" else 1
            delta = differences(a["test_mean"], a["test_std"], b["test_mean"], b["test_std"])
            detail.append(
                dict(
                    scope=scope,
                    model=m,
                    dataset=d,
                    metric=a["metric"],
                    splits=a["n_splits"],
                    groups=a["n_seeds"],
                    **delta,
                    table=table,
                    divisor=scale,
                    ours_table_units=delta["ours"] / scale,
                    paper_mean=avg,
                    paper_sd=sd,
                    table_matches_official=(
                        abs(delta["official"] / scale - avg) <= 0.00005
                        and abs(delta["official_sd"] / scale - sd) <= 0.00005
                    ),
                    ours_rank=a["rank"],
                    official_rank=b["rank"],
                    paper_rank=paper_ranks[d][m],
                )
            )
        for a, b in zip(totals, author_totals):
            m = a["model"]
            overall.append(
                dict(
                    scope=scope,
                    model=m,
                    n_models=len(models),
                    n_datasets=len(paper_ranks),
                    ours_rank=a["rank_mean"],
                    official_rank=b["rank_mean"],
                    paper_rank=statistics.mean(x[m] for x in paper_ranks.values()),
                    gain_pct=a["improvement_mean_pct"],
                    official_gain_pct=b["improvement_mean_pct"],
                    wins=a["strict_wins"],
                    losses=a["strict_losses"],
                    official_wins=b["strict_wins"],
                    official_losses=b["strict_losses"],
                )
            )
    supplement(singles, out)
    cm.write_csv(out / "pairwise.csv", pairs)
    outliers = [
        r
        for r in detail
        if r["over_one_sd"] and (r["scope"].startswith("main43") or r["scope"] == r["model"])
    ]
    cm.write_csv(out / "outliers.csv", sorted(outliers, key=lambda r: -r["abs_delta_in_sd"]))
    for name, rows in [
        ("coverage", coverage),
        ("gbdt_splits", trees),
        ("vs_official", detail),
        ("ranks_vs_paper", overall),
        ("parameter_differences", params),
        ("gains", gains),
    ]:
        cm.write_csv(out / (name + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--out", type=Path, default=A / "acceptance_20261226")
    args = parser.parse_args()
    tables = paper_tables(args.pdf)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        unpack(args.archive, tmp)
        evaluate(tmp, tables, args.out)
