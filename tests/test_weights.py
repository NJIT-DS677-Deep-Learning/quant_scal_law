"""Choice of weight files and the same-as-main guard (src/weights.py), on Hub metadata only."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import weights  # noqa: E402

MAIN = {"model.safetensors": "M" * 64, "pytorch_model.bin": "B" * 64, "config.json": None}
SHARDS = {"model-00001-of-00002.safetensors": "a" * 64, "model-00002-of-00002.safetensors": "b" * 64,
          "model.safetensors.index.json": None, "config.json": None}


class TestChoose(unittest.TestCase):
    def test_single_file_only(self):
        self.assertEqual(weights.choose({"model.safetensors": "s" * 64}, MAIN), ("single", {"model.safetensors": "s" * 64}))

    def test_split_files_only(self):
        layout, files = weights.choose(SHARDS, MAIN)
        self.assertEqual(layout, "sharded")
        self.assertEqual(sorted(files), ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])

    def test_split_files_win_over_main_copy(self):
        """The pythia-2.8b case: split files plus a single file identical to main's."""
        layout, files = weights.choose({**SHARDS, "model.safetensors": "M" * 64}, MAIN)
        self.assertEqual(layout, "sharded")
        self.assertNotIn("model.safetensors", files)

    def test_ambiguous_branch_refused(self):
        with self.assertRaisesRegex(weights.WeightsError, "not main's"):
            weights.choose({**SHARDS, "model.safetensors": "z" * 64}, MAIN)

    def test_split_files_without_index_refused(self):
        bad = {k: v for k, v in SHARDS.items() if k != "model.safetensors.index.json"}
        with self.assertRaisesRegex(weights.WeightsError, "index"):
            weights.choose(bad, MAIN)

    def test_no_weights_refused(self):
        with self.assertRaises(weights.WeightsError):
            weights.choose({"config.json": None}, MAIN)

    def test_choice_does_not_use_the_model_name(self):
        import inspect
        self.assertEqual(list(inspect.signature(weights.choose).parameters), ["files", "main_files"])


class TestGuard(unittest.TestCase):
    def test_non_final_step_with_main_weights_refused(self):
        self.assertTrue(weights.same_as_main(1000, {"model.safetensors": "M" * 64}, MAIN))

    def test_non_final_step_with_own_weights_allowed(self):
        self.assertFalse(weights.same_as_main(1000, {"model.safetensors": "s" * 64}, MAIN))

    def test_final_step_may_equal_main(self):
        self.assertFalse(weights.same_as_main(weights.FINAL_STEP, {"model.safetensors": "M" * 64}, MAIN))

    def test_bin_hash_on_main_is_not_compared(self):
        self.assertFalse(weights.same_as_main(64, {"x.safetensors": "B" * 64}, MAIN))


class FakeApi:
    """Stands in for HfApi.model_info with fixed branch contents."""
    class _Info:
        def __init__(self, sha, files):
            self.sha = sha
            self.siblings = [type("S", (), {"rfilename": n, "lfs": (type("L", (), {"sha256": h}) if h else None)})
                             for n, h in files.items()]

    def __init__(self, branches):
        self.branches = branches

    def model_info(self, repo, revision, files_metadata):
        return self._Info(f"{revision}-commit", self.branches[revision])


class TestPlan(unittest.TestCase):
    def test_plan_for_the_defective_layout(self):
        api = FakeApi({"main": MAIN, "step1000": {**SHARDS, "model.safetensors": "M" * 64}})
        p = weights.plan("pythia-2.8b", 1000, api)
        self.assertEqual(p["layout"], "sharded")
        self.assertFalse(p["same_as_main"])
        self.assertEqual(p["commit"], "step1000-commit")

    def test_plan_flags_a_branch_that_is_main(self):
        api = FakeApi({"main": MAIN, "step64": {"model.safetensors": "M" * 64}})
        self.assertTrue(weights.plan("pythia-1b", 64, api)["same_as_main"])


if __name__ == "__main__":
    unittest.main()
