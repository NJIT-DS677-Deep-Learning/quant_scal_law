"""The matching rule must reproduce the tables in sections 3 and 6 of the protocol.

Run from the repository root: python -m unittest discover tests
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matching  # noqa: E402

# (checkpoint, actual/target rounded to 2 decimals), copied from PREREGISTRATION.md.
EXPECTED = {
    1: {"pythia-70m": (143000, 1.00), "pythia-160m": (32000, 1.01), "pythia-410m": (9000, 1.01),
        "pythia-1b": (3000, 0.89), "pythia-2.8b": (1000, 0.93)},
    4: {"pythia-70m": (36000, 1.01), "pythia-160m": (8000, 1.01), "pythia-410m": (2000, 0.89),
        "pythia-1b": (1000, 1.19), "pythia-2.8b": (256, 0.95)},
    16: {"pythia-70m": (9000, 1.01), "pythia-160m": (2000, 1.01), "pythia-410m": (512, 0.92),
         "pythia-1b": (256, 1.22), "pythia-2.8b": (64, 0.95)},
}

# Target steps at C0 as printed in section 3.
EXPECTED_TARGETS = {"pythia-70m": 143000, "pythia-160m": 31801, "pythia-410m": 8947,
                    "pythia-1b": 3357, "pythia-2.8b": 1074}


class TestMatching(unittest.TestCase):
    def test_tables(self):
        for f, expected in EXPECTED.items():
            for m, n, t, s, r in matching.table(f):
                self.assertEqual(s, expected[m][0], f"{m} at C0/{f}")
                self.assertEqual(round(r, 2), expected[m][1], f"{m} at C0/{f}")

    def test_targets(self):
        for m, t in EXPECTED_TARGETS.items():
            self.assertEqual(round(matching.target_step(m)), t)

    def test_budget(self):
        self.assertEqual(f"{matching.compute('pythia-70m', 143000):.2e}", "3.40e+19")


if __name__ == "__main__":
    unittest.main()
