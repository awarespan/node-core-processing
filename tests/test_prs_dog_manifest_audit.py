import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "ml_pipeline" / "training" / "audit_prs_dog_manifests.py"
SPEC = importlib.util.spec_from_file_location("audit_prs_dog_manifests", MODULE)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class PrsDogManifestAuditTests(unittest.TestCase):
    def write_csv(self, root, name, rows):
        path = Path(root) / name
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_excluded_rows_do_not_count_as_active_split_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.write_csv(temp, "interaction.csv", [
                {"valid":"1","split":"train","interaction":"playing","dog_id":"d1","person_id":"p1","source_video_id":"s1"},
                {"valid":"1","split":"test","interaction":"no_interaction","dog_id":"d2","person_id":"p2","source_video_id":"s2"},
                {"valid":"0","split":"excluded","interaction":"petting","dog_id":"d2","person_id":"p2","source_video_id":"s2"},
            ])
            result = AUDIT.audit_manifest(path, "interaction")
            self.assertFalse(result["active_group_overlap_detected"])
            self.assertEqual(result["excluded_rows"], 1)
            self.assertEqual(result["active_rows"], 2)
            self.assertEqual(result["group_leakage"]["dog_id"]["excluded_ids_also_in_active_splits"], 1)

    def test_real_overlap_across_active_splits_is_reported(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.write_csv(temp, "dog.csv", [
                {"valid":"1","split":"train","behavior_label":"standing","dog_id":"d1","source_video_id":"s1"},
                {"valid":"1","split":"test","behavior_label":"lying","dog_id":"d1","source_video_id":"s2"},
            ])
            result = AUDIT.audit_manifest(path, "dog_behavior")
            self.assertTrue(result["active_group_overlap_detected"])
            self.assertEqual(result["group_leakage"]["dog_id"]["active_ids_shared_across_splits"], 1)

    def test_invalid_rows_are_separated_from_active_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.write_csv(temp, "dog.csv", [
                {"valid":"1","split":"train","behavior_label":"walking","dog_id":"d1","source_video_id":"s1"},
                {"valid":"0","split":"test","behavior_label":"walking","dog_id":"d2","source_video_id":"s2"},
            ])
            result = AUDIT.audit_manifest(path, "dog_behavior")
            self.assertEqual(result["valid_rows"], 1)
            self.assertEqual(result["invalid_rows"], 1)
            self.assertEqual(result["active_rows"], 1)

    def test_source_notes_coverage_is_aggregated_not_exposed(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.write_csv(temp, "dog.csv", [
                {"valid":"1","split":"train","behavior_label":"walking","dog_id":"d1","source_video_id":"s1","notes":"source_youtube_secret"},
                {"valid":"1","split":"test","behavior_label":"sitting","dog_id":"d2","source_video_id":"s2","notes":""},
            ])
            result = AUDIT.audit_manifest(path, "dog_behavior")
            self.assertEqual(result["source_note_coverage"], {
                "valid_rows_with_notes": 1,
                "valid_rows_without_notes": 1,
            })
            self.assertNotIn("source_youtube_secret", str(result))

    def test_manifest_requires_valid_split_and_label_columns(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.write_csv(temp, "bad.csv", [{"foo":"bar"}])
            with self.assertRaisesRegex(ValueError, "required"):
                AUDIT.audit_manifest(path, "dog_behavior")


if __name__ == "__main__":
    unittest.main()
