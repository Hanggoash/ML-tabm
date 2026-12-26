"""Versioned OpenML inputs and fixed train/selection/calibration/test splits."""

import hashlib
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

# OpenML data IDs identify immutable dataset versions.
DATASETS = {
    "adult": (1590, "class", "classification"),
    "bank": (1461, "Class", "classification"),
    "electricity": (44156, "class", "classification"),
    "magic": (1120, "class:", "classification"),
    "california": (43939, "median_house_value", "regression"),
    "cpu-act": (197, "usr", "regression"),
    "diamonds": (42225, "price", "regression"),
    "house16h": (574, "price", "regression"),
}
SPLIT_SEED = 2025


def download(dataset_id, cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{dataset_id}.parquet"
    url = f"https://data.openml.org/datasets/{dataset_id // 10000:04d}/{dataset_id:04d}/dataset_{dataset_id}.pq"
    if not path.exists():
        with urlopen(url, timeout=120) as response:
            payload = response.read()
        if payload[:4] != b"PAR1" or payload[-4:] != b"PAR1":
            raise ValueError(f"Unexpected Parquet response from {url}")
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temporary:
            temporary.write(payload)
        Path(temporary.name).replace(path)
    return path, url


def prepare(name, cache):
    dataset_id, target, task = DATASETS[name]
    path, url = download(dataset_id, cache)
    frame = pd.read_parquet(path)
    if frame[target].isna().any():
        raise ValueError(f"{name} contains missing labels")
    features = frame.drop(columns=target)
    if name == "magic":
        features = features.drop(columns=["ID"], errors="ignore")
    # Electricity has a date field. Hold out later dates to preserve chronology.
    if name == "electricity":
        order = np.lexsort((features["period"].to_numpy(), features["date"].to_numpy()))
    y = (
        LabelEncoder().fit_transform(frame[target])
        if task == "classification"
        else frame[target].to_numpy(dtype=np.float64)
    )
    indices = np.arange(len(frame))
    if name == "electricity":
        split = np.split(order, [int(len(order) * fraction) for fraction in (0.64, 0.72, 0.80)])
    else:

        def partition(rows, fraction, offset):
            strata = y[rows] if task == "classification" else None
            return train_test_split(
                rows, test_size=fraction, stratify=strata, random_state=SPLIT_SEED + offset
            )

        develop, test = partition(indices, 0.20, 0)
        train, valid = partition(develop, 0.20, 1)
        select, calibration = partition(valid, 0.50, 2)
        split = train, select, calibration, test

    numeric = list(features.select_dtypes(include="number").columns)
    categorical = [column for column in features if column not in numeric]
    for column in categorical:
        features[column] = features[column].astype(object).where(features[column].notna(), np.nan)
    preprocess = ColumnTransformer(
        [
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            (
                "categorical",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                categorical,
            ),
        ],
        sparse_threshold=0,
    )
    preprocess.fit(features.iloc[split[0]])
    xs = tuple(
        np.asarray(preprocess.transform(features.iloc[part]), dtype=np.float32) for part in split
    )
    ys = tuple(y[part] for part in split)
    meta = {
        "dataset": name,
        "openml_id": dataset_id,
        "url": url,
        "task": task,
        "metric": "accuracy" if task == "classification" else "rmse",
        "counts": [len(part) for part in split],
        "inputs": xs[0].shape[1],
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "split_sha256": hashlib.sha256(np.concatenate(split).astype("<i8").tobytes()).hexdigest(),
        "split_policy": "chronological" if name == "electricity" else "fixed random",
    }
    return xs, ys, meta
