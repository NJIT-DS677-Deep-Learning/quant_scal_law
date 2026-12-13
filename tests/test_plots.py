"""Tests for src/plots.py, on made-up results files only (never on real results)."""
import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import plots  # noqa: E402
from matching import MODELS, N, checkpoints  # noqa: E402


def fake(results, skip=(), override=None):
    """Made-up results: mean loss falls with log N, 4-bit adds a penalty; no real data."""
    for b, f in zip(plots.BUDGETS, (1.0, 1.2, 1.5)):
        for m, s in checkpoints(b).items():
            for p, pen in (("fp16", 0.0), ("int8", 0.01), ("int4", 0.2)):
                if (b, m, p) in skip:
                    continue
                mean = f * (6.0 - 0.3 * math.log10(N[m])) + pen
                mem = N[m] * {"fp16": 2, "int8": 1, "int4": 0.5}[p] / 2**30 + 0.2
                r = {"model": m, "step": s, "precision": p, "mean_loss": mean,
                     "peak_memory_gb": {"load": mem, "inference": mem}}
                r.update((override or {}).get((b, m, p), {}))
                (Path(results) / f"{m}_step{s}_{p}.json").write_text(json.dumps(r))


class TestPlots(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.res = Path(self.tmp.name) / "results"
        self.out = Path(self.tmp.name) / "figures"
        self.res.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_all_figures_and_table_written(self):
        fake(self.res)
        table, missing = plots.make_all(self.res, self.out)
        self.assertEqual(missing, [])
        for name in ("loss_vs_size.png", "penalty_vs_logN.png", "memory_vs_loss.png", "plotted_values.csv"):
            self.assertGreater((self.out / name).stat().st_size, 1000 if name.endswith(".png") else 10)
        # budgets share some checkpoints (pythia-2.8b at C0/4 and C0/16 is step 256 vs 64,
        # but rows are per budget), so 3 budgets x 5 models x 3 precisions rows
        self.assertEqual(len(table), 45)

    def test_penalty_is_difference_to_fp16(self):
        fake(self.res)
        table, _ = plots.make_all(self.res, self.out)
        for r in table:
            if r["precision"] == "fp16":
                self.assertIsNone(r["penalty"])
            else:
                self.assertAlmostEqual(r["penalty"], {"int8": 0.01, "int4": 0.2}[r["precision"]])

    def test_table_matches_rows(self):
        fake(self.res)
        table, _ = plots.make_all(self.res, self.out)
        with open(self.out / "plotted_values.csv") as f:
            got = list(csv.DictReader(f))
        self.assertEqual(len(got), len(table))
        self.assertEqual(float(got[0]["mean_loss"]), table[0]["mean_loss"])

    def test_missing_files_listed_and_skipped(self):
        b, m = "C0", MODELS[0]
        fake(self.res, skip={(b, m, "fp16"), (b, m, "int4")})
        table, missing = plots.make_all(self.res, self.out)
        s = checkpoints(b)[m]
        self.assertIn(f"{m}_step{s}_fp16.json", missing)
        self.assertEqual(len(table), 43)
        # without a 16-bit file there is no penalty for the remaining 8-bit row
        row = [r for r in table if r["budget"] == b and r["model"] == m]
        self.assertEqual([r["precision"] for r in row], ["int8"])
        self.assertIsNone(row[0]["penalty"])

    def test_non_finite_mean_refused(self):
        fake(self.res, override={("C0", MODELS[1], "int4"): {"mean_loss": float("nan")}})
        with self.assertRaises(ValueError):
            plots.make_all(self.res, self.out)

    def test_empty_folder_refused(self):
        with self.assertRaises(FileNotFoundError):
            plots.make_all(self.res, self.out)

    def test_missing_memory_record_tolerated(self):
        fake(self.res, override={("C0", MODELS[2], "int8"): {"peak_memory_gb": None}})
        table, _ = plots.make_all(self.res, self.out)
        row = [r for r in table if r["budget"] == "C0" and r["model"] == MODELS[2] and r["precision"] == "int8"]
        self.assertIsNone(row[0]["inference_memory_gb"])


class TestDesignAndHistogram(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.res = Path(self.tmp.name) / "results"
        self.out = Path(self.tmp.name) / "figures"
        self.res.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_design_always_written_histogram_needs_verdict(self):
        fake(self.res)
        plots.make_all(self.res, self.out)
        self.assertGreater((self.out / "design.png").stat().st_size, 1000)
        self.assertFalse((self.out / "d_histogram.png").exists())

    def test_histogram_values_are_int4_differences(self):
        loss = {"pythia-410m": [3.0, 3.1, 3.2], "pythia-1b": [3.5, 3.0, 3.4]}
        fake(self.res, override={("C0", m, "int4"): {"losses": v} for m, v in loss.items()})
        (self.res / "verdict.json").write_text(json.dumps(
            [{"budget": "C0", "A": "pythia-410m", "B": "pythia-1b"}]))
        budget, a, b, d = plots.d_values(self.res)
        self.assertEqual((budget, a, b), ("C0", "pythia-410m", "pythia-1b"))
        for x, y in zip(d, [-0.5, 0.1, -0.2]):
            self.assertAlmostEqual(x, y)
        plots.make_all(self.res, self.out)
        self.assertGreater((self.out / "d_histogram.png").stat().st_size, 1000)

