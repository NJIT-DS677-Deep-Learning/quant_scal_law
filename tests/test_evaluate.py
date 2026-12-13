"""Checks in src/evaluate.py that run without a GPU: the Wulver slice rule and the
non-finite loss check.

Run from the repository root: pytest
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluate  # noqa: E402

SLICE_2G = "NVIDIA A100-PCIE-40GB MIG 2g.10gb"
SLICE_1G = "NVIDIA A100-PCIE-40GB MIG 1g.10gb"


class TestGpuRefusal(unittest.TestCase):
    def test_wulver_2g_accepted(self):
        self.assertIsNone(evaluate.gpu_refusal("wulver", SLICE_2G, smoke=False))

    def test_wulver_1g_refused(self):
        self.assertIn("MIG 2g.10gb", evaluate.gpu_refusal("wulver", SLICE_1G, smoke=False))

    def test_smoke_exempt(self):
        self.assertIsNone(evaluate.gpu_refusal("wulver", SLICE_1G, smoke=True))

    def test_colab_not_restricted(self):
        self.assertIsNone(evaluate.gpu_refusal("colab", "Tesla T4", smoke=False))

    def test_distinct_exit_codes(self):
        self.assertEqual(len({0, 1, 2, evaluate.EXIT_WRONG_SLICE, evaluate.EXIT_NONFINITE}), 5)


class TestNonFinite(unittest.TestCase):
    def test_all_finite(self):
        self.assertEqual(evaluate.nonfinite_positions(np.array([3.1, 2.9, 4.0])), [])

    def test_positions_reported(self):
        losses = np.array([3.1, np.nan, 4.0, np.inf, -np.inf])
        self.assertEqual(evaluate.nonfinite_positions(losses), [1, 3, 4])



class TestWeightsRefusal(unittest.TestCase):
    def test_refused_when_same_as_main(self):
        plan = {"same_as_main": True, "repo": "EleutherAI/x", "revision": "step64", "files": {"model.safetensors": "M"}}
        self.assertIn("identical to main", evaluate.weights_refusal(plan))

    def test_allowed_otherwise(self):
        self.assertIsNone(evaluate.weights_refusal({"same_as_main": False}))

    def test_exit_codes_distinct(self):
        self.assertEqual(len({evaluate.EXIT_WRONG_SLICE, evaluate.EXIT_NONFINITE, evaluate.EXIT_SAME_AS_MAIN}), 3)

    def test_dataset_runs_require_eval_v2(self):
        self.assertEqual(evaluate.EVAL_TAG, "eval-v2")


if __name__ == "__main__":
    unittest.main()
