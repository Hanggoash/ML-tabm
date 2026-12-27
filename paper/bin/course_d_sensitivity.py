"""Two controlled sensitivity experiments on the same TabM training path."""

import hashlib
import time
from dataclasses import replace

import delu
import numpy as np
import sklearn.metrics
from sklearn.model_selection import train_test_split

import lib
from bin.course_d_weights import calibrated_weights

PENALTIES = (0.0, 0.005, 0.05, 0.5, 5.0)


def splits(task):
    """Keep the original 50% split exactly. Nest the calibration sets."""
    y = task.labels["val"]
    rows = np.arange(len(y))

    def half(idx, seed):
        return train_test_split(
            idx, test_size=0.5, random_state=seed,
            stratify=y[idx] if task.is_classification else None,
        )

    sel, cal = half(rows, 2025)
    rest, small = half(cal, 2026)
    left, extra = half(sel, 2026)
    return {
        0: (rows, rows[:0]),
        25: (np.concatenate([sel, rest]), small),
        50: (sel, cal),
        75: (left, np.concatenate([cal, extra])),
    }


def selection_score(task, y, pred):
    """Only the official early-stopping metric, on the selection rows."""
    if task.score.value == "rmse":
        return -float(sklearn.metrics.mean_squared_error(y, pred) ** 0.5)
    if task.score.value == "roc-auc":
        return float(sklearn.metrics.roc_auc_score(y, pred))
    if task.score.value == "accuracy":
        label = np.round(pred) if task.is_binclass else pred.argmax(axis=1)
        return float(np.mean(y == label))
    raise ValueError(task.score)


class Sensitivity:
    """Each split sees only its own validation signal and freezes at its own stop.

    The optimizer, training batches and learning rate are validation-independent.
    Multiple early stoppers may therefore share one training trajectory.
    """

    def __init__(self, task, patience):
        self.task = task
        self.rows = splits(task)
        self.stoppers = {
            pct: delu.tools.EarlyStopping(patience, mode="max") for pct in self.rows
        }
        self.states = {}
        self.best = {}
        self.stops = {}

    def observe(self, model, step, pred):
        if not np.isfinite(pred).all():
            raise ValueError("Non-finite validation prediction")
        snapshot = None
        for pct, (sel, _) in self.rows.items():
            if pct in self.stops:
                continue
            score = selection_score(self.task, self.task.labels["val"][sel], pred[sel])
            if pct not in self.best or score > self.best[pct][0]:
                if snapshot is None:
                    snapshot = {
                        k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                    }
                self.states[pct] = snapshot
                self.best[pct] = (score, step)
            self.stoppers[pct].update(score)
            if self.stoppers[pct].should_stop():
                self.stops[pct] = step
        return len(self.stops) == len(self.rows)

    def finish(self, model, evaluate, batch_size, report, output):
        start = time.monotonic()
        results = {}
        # Freeze all fits before evaluating the test set for any condition.
        for pct, (sel, cal) in self.rows.items():
            model.load_state_dict(self.states[pct])
            _, mean, heads, batch_size = evaluate(["val"], batch_size)
            y = self.task.labels["val"]
            task = replace(self.task, labels={**self.task.labels, "val": y[sel], "cal": y[cal]})
            score, step = self.best[pct]
            actual = selection_score(task, y[sel], mean["val"][sel])
            if not np.isclose(score, actual, rtol=1e-6, atol=1e-8):
                raise ValueError(f"Checkpoint mismatch for {pct}: {actual} vs {score}")
            variants = {"uniform": {"penalty": None}}
            for penalty in (PENALTIES if pct == 50 else (0.05,) if pct else ()):
                w = calibrated_weights(task, heads["val"][cal], penalty)
                variants[f"lambda-{penalty:g}"] = {
                    "penalty": penalty, "weights": w.tolist(),
                    "effective_members": float(1 / (w @ w)),
                }
            results[str(pct)] = {
                "n_selection": len(sel), "n_calibration": len(cal),
                "split_sha256": hashlib.sha256(
                    np.concatenate([sel, cal]).astype("<i8").tobytes()
                ).hexdigest(),
                "best_step": step, "stop_step": self.stops.get(pct),
                "selection_score": score, "variants": variants,
            }
        for pct, state in self.states.items():
            model.load_state_dict(state)
            _, mean, heads, batch_size = evaluate(["test"], batch_size)
            for v in results[str(pct)]["variants"].values():
                pred = (mean["test"] if v["penalty"] is None else
                        np.einsum("nk...,k->n...", heads["test"], v["weights"]))
                if not np.isfinite(pred).all():
                    raise ValueError("Non-finite test prediction")
                metrics = self.task.calculate_metrics({"test": pred}, report["prediction_type"])
                v["test"] = {k: float(x) for k, x in metrics["test"].items()
                             if k in {"score", "accuracy", "rmse", "r2", "roc-auc", "cross-entropy"}}
        report.update(
            course_d_sensitivity=results, split_seeds=[2025, 2026], eval_batch_size=batch_size,
            postprocess_seconds=time.monotonic() - start,
        )
        lib.finish(output, report)
        return report
