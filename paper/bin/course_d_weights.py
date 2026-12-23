"""Fit one global convex combination of frozen TabM members per seed."""

import numpy as np
from scipy.optimize import minimize


def fit_weights(predictions, y, classification, center, scale):
    """Use calibration rows only, with predictions shaped (rows, members, outputs).

    Supply probabilities and integer labels for classification. For regression,
    predictions are standardized, labels are raw, and center/scale come from training.
    """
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
        return loss + 0.05 * np.sum((weights - uniform) ** 2)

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
