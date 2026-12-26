import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.fetch_model_artifacts import FetchError, checked_name, safe_destination


class ModelArtifactFetcherTests(unittest.TestCase):
    def test_accepts_repo_relative_destination(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            destination = safe_destination(root, "shared/models/example.pt")
            self.assertEqual(destination, root / "shared/models/example.pt")

    def test_rejects_parent_traversal(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FetchError):
                safe_destination(Path(temporary), "../outside.pt")

    def test_rejects_absolute_destination(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(FetchError):
                safe_destination(Path(temporary), "/tmp/outside.pt")

    def test_rejects_path_that_escapes_through_symlink(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            root.mkdir()
            outside = Path(temporary) / "outside"
            outside.mkdir()
            (root / "models").symlink_to(outside, target_is_directory=True)
            with self.assertRaises(FetchError):
                safe_destination(root, "models/model.pt")

    def test_asset_names_are_restricted(self):
        self.assertEqual(checked_name("weights.pt.part0001", "asset"), "weights.pt.part0001")
        with self.assertRaises(FetchError):
            checked_name("../weights.pt", "asset")


if __name__ == "__main__":
    unittest.main()
