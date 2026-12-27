"""Check the packaged baseline reports, DONE markers, and run coverage."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results/A/records"
RAW = ROOT / "paper/exp/course/A"
EXPECTED = {"deep-single": 4980, "deep-ensemble5": 996, "gbdt": 2749}
sys.path.insert(0, str(ROOT / "paper/tools"))
from course_metrics import load_run


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify():
    audit = RESULTS / "acceptance"
    index = read_csv(RESULTS / "run_index.csv")
    deep_rows = read_csv(audit / "main43/runs.csv") + read_csv(audit / "main43-ensemble5/runs.csv")
    trees = read_csv(audit / "gbdt_runs.csv")
    tests = {row["path"]: float(row["test"]) for row in deep_rows}
    tree_hashes = {}
    for row in trees:
        path = f'paper/exp/course/A/{row["model"]}/{row["split"]}/0-evaluation/{row["seed"]}/report.json'
        tests[path] = float(row["test"])
        tree_hashes[path] = row["sha256"]
    require(len(tests) == len(index) == sum(EXPECTED.values()), "Run index size mismatch")

    counts = Counter()
    for row in index:
        path = ROOT / row["report"]
        require(path.is_relative_to(RAW) and ".." not in path.relative_to(RAW).parts, path)
        require(row["done"] == path.with_name("DONE").relative_to(ROOT).as_posix(), path)
        require(path.with_name("DONE").is_file(), f"Missing DONE for {path}")
        report = path.read_bytes()
        sha = hashlib.sha256(report).hexdigest()
        require(sha == row["sha256"] == tree_hashes.get(row["report"], sha), f"Modified report: {path}")
        payload = json.loads(report)
        run = load_run(row["model"], path)
        seed = int(row["seed_or_group"])
        require(run.dataset == row["dataset"] and run.seed == seed, path)
        require(run.test == tests.pop(row["report"]), f"Test metric mismatch: {path}")
        if row["stage"] == "deep-ensemble5":
            require(payload["config"]["seeds"] == list(range(5 * seed, 5 * seed + 5)), path)
        else:
            require(payload["config"]["seed"] == seed, path)
        counts[row["stage"]] += 1
    require(not tests and counts == EXPECTED, f"Coverage mismatch: {counts}")

    hashes = {row["config"]: row["sha256"] for row in read_csv(RESULTS / "config_sha256.csv")}
    require(len(hashes) == 578, "Configuration checksum count mismatch")
    for name, expected in [("experiment_manifest.csv", 332), ("gbdt_manifest.csv", 246)]:
        rows = read_csv(RESULTS / name)
        configs = {row["config"] for row in rows}
        require(len(rows) == len(configs) == expected, name)
        for relative in configs:
            path = ROOT / relative
            require(path.is_relative_to(RAW) and ".." not in path.relative_to(RAW).parts, path)
            require(path.is_file(), f"Missing configuration: {path}")
            require(hashlib.sha256(path.read_bytes()).hexdigest() == hashes.pop(relative), path)
    require(not hashes, "Unused configuration checksums")
    print("Verified 578 configurations and 8,725 reports with DONE files")
    print(dict(counts))


if __name__ == "__main__":
    verify()
