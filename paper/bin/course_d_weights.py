"""Fit one global convex combination of frozen TabM members per seed."""

import numpy as np
from scipy.optimize import minimize


def fit_weights(predictions, y, classification, center, scale, penalty=0.05):
    """Use calibration rows only, with predictions shaped (rows, members, outputs).

    Supply probabilities and integer labels for classification. For regression,
    predictions are standardized, labels are raw, and center/scale come from training.
    """
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("Expected a finite nonnegative penalty")
    k = predictions.shape[1]
    uniform = np.full(k, 1 / k)
    if classification:
        observed = predictions[np.arange(len(y)), :, y].astype(np.float64)
    else:
        observed = predictions[:, :, 0].astype(np.float64)
        y = (y - center) / scale

    def objective(weights):
        pooled = observed @ weights
        loss = (
            -np.log(np.clip(pooled, 1e-8, 1.0)).mean()
            if classification
            else np.mean((pooled - y) ** 2)
        )
        return loss + penalty * np.sum((weights - uniform) ** 2)

    fit = minimize(
        objective,
        uniform,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
        options={"ftol": 1e-10, "maxiter": 200},
    )
    if not fit.success:
        raise RuntimeError(f"Calibration failed: {fit.message}")
    return fit.x / fit.x.sum()


def split_validation(dataset, split_seed=2025):
    """Reserve half the official validation set before early stopping."""
    import hashlib

    from sklearn.model_selection import train_test_split

    y = dataset.task.labels["val"]
    val, cal = train_test_split(
        np.arange(len(y)),
        test_size=0.5,
        random_state=split_seed,
        stratify=y if dataset.task.is_classification else None,
    )
    for values in [*dataset.data.values(), dataset.task.labels]:
        original = values["val"]
        values["val"] = original[val]
        values["cal"] = original[cal]
    return {
        "split_seed": split_seed,
        "n_selection": len(val),
        "n_calibration": len(cal),
        "split_sha256": hashlib.sha256(
            np.concatenate([val, cal]).astype("<i8").tobytes()
        ).hexdigest(),
        "penalty": 0.05,
    }


def calibrated_weights(task, calibration, penalty=0.05):
    """Handle official binary probabilities, multiclass probabilities and raw labels."""
    y = task.labels["cal"]
    if task.is_regression:
        center, scale = map(float, (task.labels["train"].mean(), task.labels["train"].std()))
        if scale <= 0:
            raise ValueError("Training targets must have positive variance")
        predictions = (calibration[:, :, None].astype(float) - center) / scale
        weights = fit_weights(predictions, y.astype(float), False, center, scale, penalty)
    else:
        predictions = (
            np.stack([1 - calibration, calibration], axis=-1) if task.is_binclass else calibration
        )
        weights = fit_weights(predictions, y.astype(int), True, 0, 1, penalty)
    if not (np.isfinite(weights).all() and np.min(weights) >= 0 and np.isclose(weights.sum(), 1)):
        raise ValueError("Invalid fitted weights")
    return weights


def save_pair(output, report, task, heads, weights):
    """Write a companion report for the same checkpoint. No second training run."""
    import lib

    weighted_dir = output.parent.with_name("0-weighted-evaluation") / output.name
    if weighted_dir == output:
        raise ValueError("Expected a distinct directory for the uniform baseline")
    combined = {p: np.einsum("nk...,k->n...", heads[p], weights) for p in ("val", "test")}
    if not all(np.isfinite(v).all() for v in combined.values()):
        raise ValueError("Non-finite combined predictions")
    metrics = task.calculate_metrics(combined, report["prediction_type"])
    report["course_d"]["aggregation"] = "uniform"
    result = {
        **report,
        "metrics": metrics,
        "course_d": {
            **report["course_d"],
            "aggregation": "weighted",
            "weights": weights.tolist(),
            "effective_members": float(1 / (weights @ weights)),
        },
    }
    # The common training time is recorded once, in the uniform report.
    result.pop("time", None)
    weighted_dir.mkdir(parents=True, exist_ok=True)
    lib.dump_report(weighted_dir, result)
    (weighted_dir / "DONE").touch()
