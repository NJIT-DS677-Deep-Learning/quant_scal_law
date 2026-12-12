"""Decisions of scripts/wulver_resubmit.py on synthetic Slurm accounting records.

Run from the repository root: pytest
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import wulver_resubmit  # noqa: E402

SACCT = """1001|qsl_pythia-70m_143000_fp16|COMPLETED|0:0
1002|qsl_pythia-160m_32000_fp16|FAILED|3:0
1003|qsl_pythia-410m_9000_fp16|FAILED|3:0
1004|qsl_pythia-410m_9000_fp16|FAILED|3:0
1005|qsl_pythia-410m_9000_fp16|FAILED|3:0
1006|qsl_pythia-410m_9000_fp16|FAILED|3:0
1007|qsl_pythia-410m_9000_fp16|FAILED|3:0
1008|qsl_pythia-1b_3000_fp16|FAILED|4:0
1009|qsl_pythia-2.8b_1000_fp16|FAILED|3:0
1010|qsl_smoke_pythia-70m_143000_int4|FAILED|3:0
1011|qsl_eval|COMPLETED|0:0
1012|qsl_pythia-70m_143000_int4|FAILED|3:0
1013|qsl_pythia-70m_143000_int4|COMPLETED|0:0
1014|qsl_pythia-160m_32000_int4|FAILED|3:0
1015|qsl_pythia-160m_32000_int4|FAILED|3:0""".splitlines()

DONE = {("pythia-70m", "143000", "fp16"), ("pythia-70m", "143000", "int4")}


class TestDecide(unittest.TestCase):
    def setUp(self):
        actions = wulver_resubmit.decide(SACCT, queued={"qsl_pythia-2.8b_1000_fp16"},
                                         has_result=lambda m, s, p: (m, s, p) in DONE)
        self.actions = {name: (action, message) for name, action, message in actions}

    def test_wrong_slice_resubmitted(self):
        self.assertEqual(self.actions["qsl_pythia-160m_32000_fp16"][0], "resubmit")
        self.assertEqual(self.actions["qsl_pythia-160m_32000_int4"][0], "resubmit")
        self.assertIn("attempt 2", self.actions["qsl_pythia-160m_32000_int4"][1])

    def test_gives_up_after_five(self):
        self.assertEqual(self.actions["qsl_pythia-410m_9000_fp16"][0], "report")
        self.assertIn("5 wrong-slice attempts", self.actions["qsl_pythia-410m_9000_fp16"][1])

    def test_other_failure_not_resubmitted(self):
        self.assertEqual(self.actions["qsl_pythia-1b_3000_fp16"][0], "report")

    def test_queued_and_done_skipped(self):
        for name in ["qsl_pythia-2.8b_1000_fp16", "qsl_pythia-70m_143000_fp16", "qsl_pythia-70m_143000_int4"]:
            self.assertEqual(self.actions[name][0], "skip")

    def test_smoke_and_unnamed_jobs_ignored(self):
        self.assertNotIn("qsl_smoke_pythia-70m_143000_int4", self.actions)
        self.assertNotIn("qsl_eval", self.actions)


if __name__ == "__main__":
    unittest.main()
