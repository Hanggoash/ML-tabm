"""Run from paper/. Print data and split fingerprints without exporting raw samples."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    import tomllib
except ImportError:
    import tomli as tomllib

sys.path[:0] = ["tools", "bin"]
from course_d_weights import split_validation
from course_metrics import COMMON_9


def inspect(name):
    data = Path("data") / name
    info = json.loads((data / "info.json").read_text())
    digest = hashlib.sha256()
    # Require exactly the feature blocks advertised by info.json for each split.
    features = {
        "X_" + key: info[f"n_{key}_features"]
        for key in ("num", "bin", "cat")
        if info.get(f"n_{key}_features", 0)
    }
    for part in ("train", "val", "test"):
        n = info[f"{part}_size"]
        expected = {f"{key}_{part}.npy": (n, width) for key, width in features.items()}
        expected[f"Y_{part}.npy"] = (n,)
        if set(expected) != {p.name for p in data.glob(f"*_{part}.npy")}:
            raise ValueError(f"Unexpected feature blocks for {name}/{part}")
        for file in sorted(expected):
            path = data / file
            if np.load(path, mmap_mode="r", allow_pickle=False).shape != expected[file]:
                raise ValueError(f"Wrong shape for {path}")
            digest.update(file.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())

    labels = np.load(data / "Y_val.npy", allow_pickle=False)
    task = SimpleNamespace(labels={"val": labels}, is_classification=info["task_type"] != "regression")
    rows = np.arange(len(labels))
    dataset = SimpleNamespace(task=task, data={"indices": {"val": rows}})
    split = split_validation(dataset)
    indices = dataset.data["indices"]
    np.testing.assert_array_equal(np.sort(np.r_[indices["val"], indices["cal"]]), rows)
    for part in ("val", "cal"):
        np.testing.assert_array_equal(task.labels[part], labels[indices[part]])

    root = Path("exp/course/D/posthoc") / name
    for seed in range(15):
        config = tomllib.loads((root / "0-evaluation" / f"{seed}.toml").read_text())
        if (config["seed"], config["data"]["path"], config["model"]["k"]) != (seed, str(data), 32):
            raise ValueError(f"Unexpected training configuration for {name}/{seed}")
        if config["course_d_weighting"] is not True:
            raise ValueError(f"Weighting disabled for {name}/{seed}")
        # Missing reports are allowed before training. analyze_posthoc requires all pairs.
        for folder in ("0-evaluation", "0-weighted-evaluation"):
            report = root / folder / str(seed) / "report.json"
            if report.exists():
                r = json.loads(report.read_text())
                if r["config"] != config or any(r["course_d"][k] != v for k, v in split.items()):
                    raise ValueError(f"Configuration or split mismatch in {report}")
    return dict(
        dataset=name,
        task=info["task_type"],
        train=info["train_size"],
        validation=info["val_size"],
        selection=split["n_selection"],
        calibration=split["n_calibration"],
        test=info["test_size"],
        arrays_sha256=digest.hexdigest(),
        split_sha256=split["split_sha256"],
    )


if __name__ == "__main__":
    rows = [inspect(name) for name in COMMON_9]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
