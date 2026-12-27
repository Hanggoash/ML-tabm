"""Run from paper/ with the paper environment. No training required."""

import copy
import csv
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()))
import lib.data
from bin.course_d_sensitivity import PENALTIES, Sensitivity, selection_score, splits
from bin.course_d_weights import calibrated_weights


class SensitivityTests(unittest.TestCase):
    def test_partitions_and_selection_metric(self):
        rng = np.random.default_rng(0)
        with Path("../results/D/common9_inputs.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 9)
        for row in rows:
            with self.subTest(dataset=row["dataset"]):
                task = lib.data.Task.from_dir(Path("data") / row["dataset"])
                y = task.labels["val"]
                last = set()
                for pct, (sel, cal) in splits(task).items():
                    np.testing.assert_array_equal(np.sort(np.r_[sel, cal]), np.arange(len(y)))
                    self.assertTrue(last <= set(cal))
                    last = set(cal)
                    self.assertLessEqual(abs(len(cal) - pct * len(y) / 100), 1)
                    if pct == 50:
                        digest = hashlib.sha256(np.r_[sel, cal].astype("<i8").tobytes()).hexdigest()
                        self.assertEqual(digest, row["split_sha256"])
                pred = rng.random(len(y))
                if task.is_multiclass:
                    pred = rng.random((len(y), task.compute_n_classes()))
                    pred /= pred.sum(1, keepdims=True)
                kind = "labels" if task.is_regression else "probs"
                expected = task.calculate_metrics({"val": pred}, kind)["val"]["score"]
                self.assertAlmostEqual(selection_score(task, y, pred), expected)

    def test_regularization(self):
        task = copy.deepcopy(lib.data.Task.from_dir("data/churn"))
        task.labels["cal"] = y = task.labels["val"]
        pred = np.column_stack([0.1 + 0.8 * y, 0.9 - 0.8 * y])
        fits = [calibrated_weights(task, pred, x) for x in PENALTIES]
        np.testing.assert_array_equal(calibrated_weights(task, pred), fits[PENALTIES.index(0.05)])
        self.assertTrue(np.all(np.diff([w @ w for w in fits]) <= 1e-6))
        self.assertGreater(fits[0][0], fits[-1][0])
        for bad in [-0.05, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                calibrated_weights(task, pred, bad)

    def test_frozen_stoppers(self):
        task = lib.data.Task.from_dir("data/churn")
        s = Sensitivity(task, patience=2)
        model = torch.nn.Linear(1, 1)
        y = task.labels["val"]
        pred = np.zeros_like(y, dtype=float)
        sel, cal = s.rows[50]
        for step in range(1, 5):
            with torch.no_grad():
                model.weight.fill_(step)
            if step == 2:
                pred[cal] = y[cal]
            if step == 4:
                pred[sel] = y[sel]
            s.observe(model, step, pred)
        # Half-split selector never saw step 2's improvement on calibration rows.
        self.assertEqual(s.stops[50], 3)
        self.assertEqual(s.best[50][1], 1)
        self.assertEqual(s.states[50]["weight"].item(), 1)
        self.assertEqual(s.best[0][1], 4)
        self.assertEqual(s.states[0]["weight"].item(), 4)

    def test_all_fits_precede_test_inference(self):
        task = lib.data.Task.from_dir("data/california")
        model = torch.nn.Linear(1, 1)
        s = Sensitivity(task, patience=1)
        trace = []
        rng = np.random.default_rng(1)
        data = {p: rng.random((len(task.labels[p]), 3)) for p in ["val", "test"]}

        def evaluate(parts, batch):
            part, = parts
            trace.append(part)
            return {}, {part: data[part].mean(1)}, {part: data[part]}, batch

        def fit(t, x, penalty):
            trace.append("fit")
            self.assertEqual(len(x), len(t.labels["cal"]))
            return calibrated_weights(t, x, penalty)

        s.observe(model, 1, data["val"].mean(1))
        self.assertTrue(s.observe(model, 2, data["val"].mean(1)))
        with tempfile.TemporaryDirectory() as tmp, patch(
            "bin.course_d_sensitivity.calibrated_weights", side_effect=fit
        ), patch("lib.finish"):
            rep = s.finish(model, evaluate, 256, {"prediction_type": "labels"}, Path(tmp))
        self.assertEqual(trace.count("fit"), 7)
        self.assertEqual(trace[-4:], ["test"] * 4)
        self.assertNotIn("test", trace[:-4])
        self.assertEqual([len(g["variants"]) for g in rep["course_d_sensitivity"].values()],
                         [1, 2, 6, 2])


if __name__ == "__main__":
    unittest.main()
