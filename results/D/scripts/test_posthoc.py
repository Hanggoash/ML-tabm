"""Checks for D's calibration path. Run from paper/."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path.cwd() / "bin"))
from course_d_weights import calibrated_weights, split_validation


class TestPosthoc(unittest.TestCase):
    def test_disjoint_and_fixed(self):
        rows = np.arange(101)

        def build():
            return SimpleNamespace(
                task=SimpleNamespace(labels={"val": rows % 2}, is_classification=True),
                data={
                    "x_num": {"val": rows, "train": rows[:5], "test": rows[:8]},
                    "y": {"val": rows % 2},
                },
            )

        ds = build()
        self.assertEqual(split_validation(ds), split_validation(build()))
        features = ds.data["x_num"]
        np.testing.assert_array_equal(np.sort(np.r_[features["val"], features["cal"]]), rows)
        for part in ("cal", "val"):
            np.testing.assert_array_equal(ds.task.labels[part], features[part] % 2)
        np.testing.assert_array_equal(features["train"], rows[:5])
        np.testing.assert_array_equal(features["test"], rows[:8])

    def test_fit(self):
        for classes in (0, 2, 9):
            with self.subTest(classes=classes):
                y = np.arange(90) % (classes or 10)
                task = SimpleNamespace(
                    labels={"cal": y, "train": y},
                    is_regression=not classes,
                    is_binclass=classes == 2,
                )
                if classes == 9:
                    pred = np.eye(classes)[y]
                    bad = np.roll(pred, 1, axis=-1)
                else:
                    pred, bad = y.astype(float), 1.0 - y
                heads = np.stack([pred, bad], axis=1)
                w = calibrated_weights(task, heads)
                self.assertAlmostEqual(float(w.sum()), 1)
                self.assertTrue(w[0] > w[1] >= 0)
                np.testing.assert_allclose(
                    calibrated_weights(task, heads[:, ::-1]), w[::-1], atol=1e-5
                )
                identical = np.repeat(heads[:, :1], 32, axis=1)
                np.testing.assert_allclose(
                    calibrated_weights(task, identical), np.full(32, 1 / 32), atol=1e-6
                )


if __name__ == "__main__":
    unittest.main()
