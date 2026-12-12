"""The verdict rule on synthetic results files: all three verdicts, the fallback and section 7.

Run from the repository root: pytest
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import analysis  # noqa: E402
from matching import MODELS, checkpoints  # noqa: E402

RNG = np.random.default_rng(0)


def write(results, budget, fp16_means, int4_means=None, platform="wulver", int4_platform=None):
    """Synthetic results: 1,000 noisy losses per configuration with the given means."""
    steps = checkpoints(budget)
    for precision, means in [("fp16", fp16_means), ("int4", int4_means or {})]:
        for m, mu in means.items():
            losses = mu + RNG.normal(0, 0.3, 1000)
            plat = int4_platform if (precision == "int4" and int4_platform) else platform
            data = {"model": m, "step": steps[m], "precision": precision, "sample_sha256": "x",
                    "platform": plat,
                    "losses": losses.tolist(), "mean_loss": float(losses.mean())}
            analysis.result_path(results, m, steps[m], precision).write_text(json.dumps(data))


FP16 = dict(zip(MODELS, [4.0, 3.5, 3.4, 3.6, 3.9]))   # A = pythia-410m, B = pythia-1b


class TestVerdict(unittest.TestCase):
    def setUp(self):
        global RNG
        RNG = np.random.default_rng(0)   # same data in every test, whatever the test order
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def verdict(self):
        return analysis.primary_verdict(self.dir)

    def test_claim_holds(self):
        write(self.dir, "C0", FP16, {"pythia-410m": 3.8, "pythia-1b": 3.7})
        res = self.verdict()
        self.assertEqual((res[0]["A"], res[0]["B"]), ("pythia-410m", "pythia-1b"))
        self.assertEqual(res[-1]["verdict"], "Claim holds")

    def test_claim_fails(self):
        write(self.dir, "C0", FP16, {"pythia-410m": 3.6, "pythia-1b": 3.7})
        self.assertEqual(self.verdict()[-1]["verdict"], "Claim fails")

    def test_not_supported(self):
        write(self.dir, "C0", FP16, {"pythia-410m": 3.7, "pythia-1b": 3.7})
        res = self.verdict()[-1]
        self.assertEqual(res["verdict"], "Claim not supported")
        self.assertLess(res["ci95"][0], 0)
        self.assertGreater(res["ci95"][1], 0)

    def test_fallback_to_c0_over_4(self):
        largest_best = dict(zip(MODELS, [4.0, 3.9, 3.8, 3.7, 3.6]))
        write(self.dir, "C0", largest_best)
        write(self.dir, "C0/4", FP16, {"pythia-410m": 3.8, "pythia-1b": 3.7})
        res = self.verdict()
        self.assertEqual([r["budget"] for r in res], ["C0", "C0/4"])
        self.assertIsNone(res[0]["verdict"])
        self.assertEqual(res[-1]["verdict"], "Claim holds")

    def test_untestable_with_these_models(self):
        largest_best = dict(zip(MODELS, [4.0, 3.9, 3.8, 3.7, 3.6]))
        for budget in analysis.BUDGET_ORDER:
            write(self.dir, budget, largest_best)
        self.assertEqual(self.verdict()[-1]["verdict"], "Untestable with these models")

    def test_missing_int4_is_untestable(self):
        write(self.dir, "C0", FP16, {"pythia-410m": 3.8})
        self.assertTrue(self.verdict()[-1]["verdict"].startswith("Untestable"))

    def test_mixed_platforms_refused(self):
        write(self.dir, "C0", FP16, {"pythia-410m": 3.8, "pythia-1b": 3.7}, int4_platform="colab")
        with self.assertRaises(AssertionError):
            self.verdict()

    def test_interval_matches_scipy(self):
        d = RNG.normal(0.1, 1, 1000)
        mean, lo, hi = analysis.paired_interval(d)
        ref = analysis.stats.ttest_1samp(d, 0).confidence_interval(0.95)
        self.assertAlmostEqual(lo, ref.low)
        self.assertAlmostEqual(hi, ref.high)


if __name__ == "__main__":
    unittest.main()
