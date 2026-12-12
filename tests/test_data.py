"""Checks on experiments/sample_ids.csv. The rebuild test downloads the parquet file and tokenizer.

Run from the repository root: python -m unittest discover tests
"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data  # noqa: E402


class TestSampleIds(unittest.TestCase):
    def setUp(self):
        self.ids = pd.read_csv(data.SAMPLE_IDS)

    def test_no_article_text(self):
        self.assertEqual(list(self.ids.columns), ["row", "link"])

    def test_size_and_uniqueness(self):
        self.assertEqual(len(self.ids), 1000)
        self.assertTrue(self.ids["row"].is_unique)
        self.assertTrue(self.ids["link"].is_unique)

    def test_rebuild_is_identical(self):
        # build_sample asserts the counts 2,671, 2,668, 1,747, 1,204 and 1,000.
        sample = data.build_sample(data.read_articles(), data.tokenizer())
        self.assertEqual(list(sample.index), list(self.ids["row"]))
        self.assertEqual(list(sample["link"]), list(self.ids["link"]))


if __name__ == "__main__":
    unittest.main()
