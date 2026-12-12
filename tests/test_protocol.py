"""PREREGISTRATION.md must be identical to the version at the git tag prereg-frozen.

The file is never edited, with no exceptions. Run from the repository root: pytest
"""
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN_COMMIT = "a7de0329228f7494feb8bb3b08fe1b55e80d3ad3"


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, check=True).stdout


class TestProtocolFrozen(unittest.TestCase):
    def test_tag_points_to_freeze_commit(self):
        self.assertEqual(git("rev-parse", "prereg-frozen^{commit}").decode().strip(), FROZEN_COMMIT)

    def test_file_matches_tag(self):
        frozen = git("show", "prereg-frozen:PREREGISTRATION.md")
        current = (ROOT / "PREREGISTRATION.md").read_bytes()
        self.assertEqual(current, frozen, "PREREGISTRATION.md differs from tag prereg-frozen; restore it with "
                                          "git checkout prereg-frozen -- PREREGISTRATION.md")


if __name__ == "__main__":
    unittest.main()
