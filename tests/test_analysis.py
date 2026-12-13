"""The verdict rule on synthetic results files: all three verdicts, the fallback, section 7,
and the refusal of non-finite or inconsistent files.

Run from the repository root: pytest
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import analysis  # noqa: E402
from matching import MODELS, checkpoints  # noqa: E402

GPU = "NVIDIA A100-PCIE-40GB MIG 2g.10gb"
FP16 = dict(zip(MODELS, [4.0, 3.5, 3.4, 3.6, 3.9]))   # A = pythia-410m, B = pythia-1b
LARGEST_BEST = dict(zip(MODELS, [4.0, 3.9, 3.8, 3.7, 3.6]))


def write(results, budget, fp16_means, int4_means=None, override=None):
    """Synthetic results: 1,000 noisy losses per configuration with the given means.

    override maps "<model> <precision>" to fields replaced in that file.
    """
    rng = np.random.default_rng(0)
    steps = checkpoints(budget)
    for precision, means in [("fp16", fp16_means), ("int4", int4_means or {})]:
        for m, mu in means.items():
            losses = mu + rng.normal(0, 0.3, 1000)
            data = {"model": m, "step": steps[m], "precision": precision, "platform": "wulver", "gpu": GPU,
                    "sample_sha256": "x", "n_docs": 1000, "batch_size": 1, "smoke": False, "git_commit": "c",
                    "weights": {"layout": "single", "files": {"model.safetensors": f"{m}-{precision}"}},
                    "losses": losses.tolist(), "mean_loss": float(losses.mean())}
            data.update((override or {}).get(f"{m} {precision}", {}))
            analysis.result_path(results, m, steps[m], precision).write_text(json.dumps(data))


class TestVerdict(unittest.TestCase):
    def setUp(self):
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
        self.assertEqual(res[-1]["gpu"], GPU)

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
        write(self.dir, "C0", LARGEST_BEST)
        write(self.dir, "C0/4", FP16, {"pythia-410m": 3.8, "pythia-1b": 3.7})
        res = self.verdict()
        self.assertEqual([r["budget"] for r in res], ["C0", "C0/4"])
        self.assertIsNone(res[0]["verdict"])
        self.assertEqual(res[-1]["verdict"], "Claim holds")

    def test_untestable_with_these_models(self):
        for budget in analysis.BUDGET_ORDER:
            write(self.dir, budget, LARGEST_BEST)
        self.assertEqual(self.verdict()[-1]["verdict"], "Untestable with these models")

    def test_missing_int4_is_untestable(self):
        write(self.dir, "C0", FP16, {"pythia-410m": 3.8})
        self.assertTrue(self.verdict()[-1]["verdict"].startswith("Untestable"))

    def test_interval_matches_scipy(self):
        d = np.random.default_rng(1).normal(0.1, 1, 1000)
        mean, lo, hi = analysis.paired_interval(d)
        ref = analysis.stats.ttest_1samp(d, 0).confidence_interval(0.95)
        self.assertAlmostEqual(lo, ref.low)
        self.assertAlmostEqual(hi, ref.high)

    def test_verdict_json_saved(self):
        write(self.dir, "C0", FP16, {"pythia-410m": 3.8, "pythia-1b": 3.7})
        with mock.patch.object(sys, "argv", ["analysis.py", "--results", self.dir]), mock.patch("builtins.print"):
            analysis.main()
        saved = json.loads((Path(self.dir) / "verdict.json").read_text())
        self.assertEqual(saved[-1]["verdict"], "Claim holds")


class TestRefusals(unittest.TestCase):
    """Each check of analysis.check_files, on a 16-bit file (before A is chosen) or a 4-bit file."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def refused(self, label, fields, message):
        write(self.dir, "C0", FP16, {"pythia-410m": 3.8, "pythia-1b": 3.7}, override={label: fields})
        with self.assertRaisesRegex(analysis.ResultsError, message):
            analysis.primary_verdict(self.dir)

    def test_nonfinite_loss(self):
        losses = [3.0] * 999 + [float("nan")]
        self.refused("pythia-160m fp16", {"losses": losses}, "non-finite")

    def test_infinite_loss_in_int4(self):
        losses = [3.0] * 999 + [float("inf")]
        self.refused("pythia-1b int4", {"losses": losses}, "non-finite")

    def test_nonfinite_mean(self):
        self.refused("pythia-70m fp16", {"mean_loss": float("nan")}, "non-finite")

    def test_wrong_n_docs(self):
        self.refused("pythia-70m fp16", {"n_docs": 999}, "1000 documents")

    def test_missing_weight_record(self):
        self.refused("pythia-410m fp16", {"weights": {}}, "weight files")

    def test_different_git_commit(self):
        self.refused("pythia-1b int4", {"git_commit": "other"}, "git_commit")

    def test_wrong_batch_size(self):
        self.refused("pythia-2.8b fp16", {"batch_size": 4}, "batch_size")

    def test_smoke_file(self):
        self.refused("pythia-410m int4", {"smoke": True}, "smoke")

    def test_different_sample(self):
        self.refused("pythia-1b fp16", {"sample_sha256": "y"}, "sample_sha256")

    def test_different_platform(self):
        self.refused("pythia-1b int4", {"platform": "colab"}, "platform")

    def test_different_gpu(self):
        self.refused("pythia-410m int4", {"gpu": "NVIDIA A100-PCIE-40GB MIG 1g.10gb"}, "gpu")


if __name__ == "__main__":
    unittest.main()
