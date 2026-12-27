"""Audit D's eleven conditions per training run. Run from paper/, no data needed."""

import argparse
import csv
import hashlib
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

try:
    import tomllib
except ImportError:
    import tomli as tomllib

sys.path.insert(0, str(Path.cwd() / "tools"))
import course_metrics as cm

RAW = Path("exp/course/D/sensitivity")
D = Path("../results/D")
REFERENCE_SHA = "146be58fb538b43c8129447b050f1421daae946abe4fd37a455251eba81a5019"
GRID = {0: (), 25: (0.05,), 50: (0.0, 0.005, 0.05, 0.5, 5.0), 75: (0.05,)}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_reference():
    """Original D archive contains A@2631e607 MLP and TabM per-seed records."""
    p = D / "common9_15seeds/runs.csv"
    raw = p.read_bytes()
    require(hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == REFERENCE_SHA, p)
    runs = {}
    for r in csv.DictReader(raw.decode("utf-8-sig").splitlines()):
        if r["model"] not in ("tabm", "mlp"):
            continue
        for k in ["val", "test", "test_r2", "test_roc_auc", "time_s"]:
            r[k] = float(r[k]) if r[k] else None
        for k in ["seed", "n_parameters"]:
            r[k] = int(r[k])
        key = r["model"], r["dataset"], r["seed"]
        require(key not in runs and "4090" in r["gpu"], key)
        runs[key] = cm.Run(**r)
    require(len(runs) == 2 * 9 * 15, "Incomplete A archive")
    return runs


def condition(pct, penalty):
    return f"cal{pct}-" + ("uniform" if penalty is None else f"lambda-{penalty:g}")


def read_one(name, seed, ref, splits, info):
    folder = RAW / name / "0-evaluation"
    path = folder / str(seed) / "report.json"
    require(path.with_name("DONE").is_file(), f"Incomplete {path}")
    rep = json.loads(path.read_text())
    cfg = tomllib.loads((folder / f"{seed}.toml").read_text())
    old = RAW.with_name("posthoc") / name / "0-evaluation" / str(seed) / "report.json"
    orig = json.loads(old.read_text())
    old_w = json.loads(old.parents[1].with_name("0-weighted-evaluation").joinpath(
        str(seed), "report.json").read_text())
    expected = dict(orig["config"])
    require(expected.pop("course_d_weighting"), old)
    expected["course_d_sensitivity"] = True
    require(cfg == rep["config"] == expected, path)
    require(cfg["seed"] == seed and cfg["data"]["path"] == f"data/{name}", path)
    require(rep["split_seeds"] == [2025, 2026] and cfg["model"]["k"] == 32, path)
    require(rep["n_parameters"] == ref.n_parameters == orig["n_parameters"], path)
    require(len(rep["gpus"]) == 1 and "4090" in rep["gpus"][0], path)
    groups = rep["course_d_sensitivity"]
    require(set(groups) == set(map(str, GRID)), path)
    runs, rows = {}, {}
    for pct, penalties in GRID.items():
        s = groups[str(pct)]
        sel, cal = s["n_selection"], s["n_calibration"]
        require(sel + cal == int(info["validation"]) and abs(cal - (sel + cal) * pct / 100) <= 1, path)
        fp = s["split_sha256"]
        require(splits.setdefault((name, pct), fp) == fp, f"Unstable split {path}")
        if pct == 50:
            require(fp == orig["course_d"]["split_sha256"] == info["split_sha256"], path)
        step, stop = s["best_step"], s["stop_step"]
        require(step > 0 and step % rep["epoch_size"] == 0, path)
        require(stop - step == cfg["patience"] * rep["epoch_size"], f"Early stop {path}")
        require(math.isfinite(s["selection_score"]), path)
        variants = s["variants"]
        require(set(variants) == {"uniform", *(f"lambda-{v:g}" for v in penalties)}, path)
        for key, v in variants.items():
            penalty = v["penalty"]
            label = condition(pct, penalty)
            require(label == f"cal{pct}-{key}", path)
            w = v.get("weights", [1 / 32] * 32)
            require((penalty is None) == ("weights" not in v), path)
            require(len(w) == 32 and min(w) >= 0 and abs(sum(w) - 1) < 1e-8, path)
            effective = 1 / sum(a * a for a in w)
            require(math.isclose(v.get("effective_members", 32), effective), path)
            t = v["test"]
            require(all(math.isfinite(x) for x in t.values()), path)
            # val is the uniform checkpoint selection metric. No weighted validation
            # metric is used or exported. cm.Run is used for its test definitions.
            r = cm.Run(label, name, name, seed, ref.metric, abs(s["selection_score"]),
                       t[ref.metric], t.get("r2"), t.get("roc-auc"), None,
                       rep["n_parameters"], rep["gpus"][0], str(path))
            require(r.score == t["score"] and math.isfinite(r.relative_base), path)
            runs[label] = r
            rows[label] = dict(
                dataset=name, seed=seed, condition=label, calibration_pct=pct, penalty=penalty,
                metric=r.metric, test=r.test, test_r2=r.test_r2, n_selection=sel, n_calibration=cal,
                best_epoch=step // rep["epoch_size"], stop_epoch=stop // rep["epoch_size"],
                effective_members=effective, max_weight=max(w), split_sha256=fp,
            )
    for label, r in runs.items():
        pct = rows[label]["calibration_pct"]
        u, full = condition(pct, None), condition(0, None)
        if rows[label]["best_epoch"] == rows[full]["best_epoch"]:
            require(runs[u].score == runs[full].score, f"Identical checkpoint differs: {path}")
        rows[label].update(
            delta_weighting=r.score - runs[u].score,
            delta_selection=runs[u].score - runs[full].score,
            delta_total=r.score - runs[full].score,
            delta_default=r.score - runs[condition(50, 0.05)].score,
            delta_A_tabm=r.score - ref.score,
        )
    audit = dict(dataset=name, seed=seed, metric=ref.metric,
                 original_epoch=orig["best_step"] // orig["epoch_size"],
                 repeat_epoch=rows[condition(50, None)]["best_epoch"],
                 uniform_diff=runs[condition(50, None)].test - orig["metrics"]["test"][ref.metric],
                 weighted_diff=runs[condition(50, 0.05)].test - old_w["metrics"]["test"][ref.metric],
                 train_s=cm._seconds(rep["time"]), postprocess_s=rep["postprocess_seconds"])
    return runs, rows, audit


def contrast(a, b, key):
    """Retain paired deltas, as well as the separate Appendix D.3 decision."""
    require([r.seed for r in a] == [r.seed for r in b], key)
    diff = [x.score - y.score for x, y in zip(a, b)]
    mean, std = cm.mean_std(diff)
    return {
        f"{key}_delta": mean, f"{key}_sd": std,
        f"{key}_wins": sum(x > 0 for x in diff), f"{key}_ties": diff.count(0),
        f"{key}_losses": sum(x < 0 for x in diff),
        f"{key}_strict_wins": int(cm.strictly_better(a, b)),
        f"{key}_strict_losses": int(cm.strictly_better(b, a)),
    }


def summarize(name, count, reference, splits, info):
    runs = defaultdict(list)
    rows = defaultdict(list)
    audit = []
    mlp = [reference["mlp", name, i] for i in range(count)]
    tabm = [reference["tabm", name, i] for i in range(count)]
    for i in range(count):
        sample, records, check = read_one(name, i, tabm[i], splits, info)
        for label, r in sample.items():
            runs[label].append(r)
            rows[label].append(records[label])
        audit.append(check)
    summary = []
    full = condition(0, None)
    default = condition(50, 0.05)
    for label, a in runs.items():
        first = rows[label][0]
        pct = first["calibration_pct"]
        u = condition(pct, None)
        avg, sd = cm.mean_std([r.test for r in a])
        lift = cm.relative_improvement(a, mlp)
        uniform = cm.relative_improvement(runs[u], mlp)
        full_lift = cm.relative_improvement(runs[full], mlp)
        baseline = cm.relative_improvement(tabm, mlp)
        summary.append(dict(
            dataset=name, condition=label, n_seeds=count, metric=a[0].metric,
            calibration_pct=pct, penalty=first["penalty"],
            n_selection=first["n_selection"], n_calibration=first["n_calibration"],
            test_mean=avg, test_sd=sd,
            effective_members=st.mean(r["effective_members"] for r in rows[label]),
            changed_epoch=sum(x["best_epoch"] != y["best_epoch"]
                              for x, y in zip(rows[label], rows[full])),
            lift_pct=lift, A_tabm_pct=baseline, selection_pp=uniform - full_lift,
            weighting_pp=lift - uniform, total_pp=lift - full_lift,
            vs_default_pp=lift - cm.relative_improvement(runs[default], mlp),
            **contrast(a, runs[u], "weighting"), **contrast(a, runs[full], "total"),
            **contrast(a, runs[default], "vs_default"), **contrast(a, tabm, "vs_A_tabm"),
        ))
    return summary, [r for block in rows.values() for r in block], audit


def aggregate(summary):
    labels = dict.fromkeys(r["condition"] for r in summary)
    overall = []
    for label in labels:
        group = [r for r in summary if r["condition"] == label]
        first = group[0]
        row = dict(condition=label, calibration_pct=first["calibration_pct"],
                   penalty=first["penalty"], n_datasets=len(group), n_seeds=first["n_seeds"])
        for k in ["effective_members", "lift_pct", "A_tabm_pct", "selection_pp", "weighting_pp",
                  "total_pp", "vs_default_pp"]:
            row[k] = st.mean(r[k] for r in group)
        for k in first:
            if k == "changed_epoch" or k.endswith(("_wins", "_ties", "_losses")):
                row[k] = sum(r[k] for r in group)
        for k in ["weighting_pp", "total_pp", "vs_default_pp"]:
            row[k + "_positive_tasks"] = sum(r[k] > 0 for r in group)
            row[k + "_median"] = st.median(r[k] for r in group)
            if len(group) > 1:
                # One dataset can dominate macro averages, especially with R².
                leave_one_out = [st.mean(x[k] for x in group if x is not omitted)
                                 for omitted in group]
                row[k + "_loo_min"] = min(leave_one_out)
                row[k + "_loo_max"] = max(leave_one_out)
        require(abs(row["weighting_pp"] + row["selection_pp"] - row["total_pp"]) < 1e-9, label)
        overall.append(row)
    return overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, choices=(5, 15), default=15)
    args = parser.parse_args()
    reference = read_reference()
    with (D / "common9_inputs.csv").open() as f:
        inputs = {r["dataset"]: r for r in csv.DictReader(f)}
    rows, summary, audit, splits = [], [], [], {}
    for name in cm.COMMON_9:
        table, records, checks = summarize(name, args.seeds, reference, splits, inputs[name])
        rows.extend(records)
        summary.extend(table)
        audit.extend(checks)
    require(len(rows) == 9 * args.seeds * 11, "Incomplete data")
    dest = D / ("sensitivity" if args.seeds == 15 else "sensitivity_5seeds")
    for fn, data in [("runs", rows), ("by_dataset", summary), ("overall", aggregate(summary)),
                     ("replication", audit)]:
        cm.write_csv(dest / f"{fn}.csv", data)
    print(dest, len(audit), "training paths,", len(rows), "conditions")
    print("Recorded training and postprocessing seconds (summed across workers):",
          sum(r["train_s"] for r in audit), sum(r["postprocess_s"] for r in audit))


if __name__ == "__main__":
    main()
