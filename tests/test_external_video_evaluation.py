import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "ml_pipeline"
    / "training"
    / "external_video_evaluation.py"
)
SPEC = importlib.util.spec_from_file_location("external_video_evaluation", MODULE_PATH)
EVALUATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVALUATOR)


class ExternalVideoEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.video0 = self.root / "clip-0.mp4"
        self.video1 = self.root / "clip-1.mp4"
        self.video0.write_bytes(b"fake-blurred-video-zero")
        self.video1.write_bytes(b"fake-blurred-video-one")
        self.hash0 = hashlib.sha256(self.video0.read_bytes()).hexdigest()
        self.hash1 = hashlib.sha256(self.video1.read_bytes()).hexdigest()
        self.labels = ["ordinary_activity", "violent_action"]
        self.mapping = {
            "non-violent": "ordinary_activity",
            "violent": "violent_action",
        }
        self.rows = [
            {
                "path": "clip-0.mp4",
                "label": "non-violent",
                "source_id": "vid_harvard_2024",
                "split": "external_test",
                "variant": "blurred",
                "sha256": self.hash0,
                "clip_id": "clip-0",
                "source_group_id": "recording-0",
                "participant_id": "participant-0",
            },
            {
                "path": "clip-1.mp4",
                "label": "violent",
                "source_id": "vid_harvard_2024",
                "split": "external_test",
                "variant": "blurred",
                "sha256": self.hash1,
                "clip_id": "clip-1",
                "source_group_id": "recording-1",
                "participant_id": "participant-1",
            },
        ]

    def tearDown(self):
        self.temp.cleanup()

    def validate(self, rows=None, reference_hashes=None):
        return EVALUATOR.validate_rows(
            self.rows if rows is None else rows,
            self.root,
            "vid_harvard_2024",
            self.mapping,
            self.labels,
            set() if reference_hashes is None else reference_hashes,
        )

    def valid_source_authorization(self):
        return {
            "source_id": "vid_harvard_2024",
            "dataset_doi": "10.7910/DVN/N4LNZD",
            "dataset_version": "2.0",
            "dataset_license_spdx": "CC0-1.0",
            "rights_status": "verified",
            "file_manifest_verified": True,
            "media_checksums_verified": True,
            "evaluation_authorized": True,
            "owner_research_authorized": True,
            "commercial_use_authorized": False,
            "variant": "blurred",
            "group_unit": "clip_only",
        }

    def test_source_authorization_blocks_missing_file_manifest(self):
        authorization = self.valid_source_authorization()
        authorization["file_manifest_verified"] = False
        with self.assertRaisesRegex(ValueError, "file manifest"):
            EVALUATOR.validate_source_authorization(
                authorization, "vid_harvard_2024"
            )

    def test_source_authorization_blocks_unverified_media_checksums(self):
        authorization = self.valid_source_authorization()
        authorization["media_checksums_verified"] = False
        with self.assertRaisesRegex(ValueError, "media checksums"):
            EVALUATOR.validate_source_authorization(
                authorization, "vid_harvard_2024"
            )

    def test_source_authorization_accepts_fully_verified_cc0_record(self):
        EVALUATOR.validate_source_authorization(
            self.valid_source_authorization(), "vid_harvard_2024"
        )

    def test_current_vid_access_review_manifest_remains_blocked(self):
        manifest_path = (
            Path(__file__).resolve().parents[1]
            / "datasets"
            / "manifests"
            / "vid_2024_access_review.json"
        )
        import json
        authorization = json.loads(manifest_path.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ValueError, "fully verified"):
            EVALUATOR.validate_source_authorization(
                authorization, "vid_harvard_2024"
            )

    def test_valid_blurred_external_test_manifest(self):
        result = self.validate()
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["label"], "ordinary_activity")
        self.assertEqual(result[1]["label"], "violent_action")
        self.assertEqual(result[0]["source_group_id"], "recording-0")

    def test_training_or_validation_split_is_rejected(self):
        rows = [dict(row) for row in self.rows]
        rows[0]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "external_test"):
            self.validate(rows)

    def test_raw_media_variant_is_rejected(self):
        rows = [dict(row) for row in self.rows]
        rows[0]["variant"] = "raw"
        with self.assertRaisesRegex(ValueError, "blurred"):
            self.validate(rows)

    def test_wrong_source_id_is_rejected(self):
        rows = [dict(row) for row in self.rows]
        rows[0]["source_id"] = "airtlab_2020"
        with self.assertRaisesRegex(ValueError, "Unexpected source"):
            self.validate(rows)

    def test_path_traversal_is_rejected(self):
        rows = [dict(row) for row in self.rows]
        rows[0]["path"] = "../outside.mp4"
        with self.assertRaisesRegex(ValueError, "Unsafe path"):
            self.validate(rows)

    def test_hash_mismatch_is_rejected(self):
        rows = [dict(row) for row in self.rows]
        rows[0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.validate(rows)

    def test_reference_training_media_overlap_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlaps AIRT-Lab"):
            self.validate(reference_hashes={self.hash0})

    def test_symlinked_media_path_is_rejected(self):
        link = self.root / "linked.mp4"
        try:
            link.symlink_to(self.video0)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable on this platform")
        rows = [dict(row) for row in self.rows]
        rows[0]["path"] = "linked.mp4"
        with self.assertRaisesRegex(ValueError, "Symlink not allowed"):
            self.validate(rows)

    def test_invalid_reference_hash_is_rejected(self):
        reference = self.root / "reference.csv"
        reference.write_text("sha256\nnot-a-sha\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid reference SHA-256"):
            EVALUATOR.load_reference_hashes(reference)

    def test_unmapped_label_is_rejected(self):
        rows = [dict(row) for row in self.rows]
        rows[0]["label"] = "uncertain"
        with self.assertRaisesRegex(ValueError, "Unmapped label"):
            self.validate(rows)

    def test_duplicate_media_hash_is_rejected(self):
        rows = [dict(row) for row in self.rows]
        self.video1.write_bytes(self.video0.read_bytes())
        duplicate_hash = hashlib.sha256(self.video1.read_bytes()).hexdigest()
        rows[1]["sha256"] = duplicate_hash
        with self.assertRaisesRegex(ValueError, "Duplicate external media"):
            self.validate(rows)

    def test_metrics_return_confusion_and_macro_scores(self):
        result = EVALUATOR.metrics(
            [0, 0, 1, 1],
            [0, 1, 1, 1],
            self.labels,
        )
        self.assertEqual(result["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual(result["accuracy"], 0.75)
        self.assertAlmostEqual(result["balanced_accuracy"], 0.75)
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 0.8) / 2)

    def test_source_group_metrics_average_logits(self):
        rows = [
            {"source_group_id": "a", "label_index": 0},
            {"source_group_id": "a", "label_index": 0},
            {"source_group_id": "b", "label_index": 1},
        ]
        logits = [[3.0, 0.0], [1.0, 0.0], [0.0, 3.0]]
        result = EVALUATOR.grouped_metrics(rows, logits, self.labels)
        self.assertEqual(result["source_groups"], 2)
        self.assertEqual(result["accuracy"], 1.0)

    def test_mixed_labels_within_recording_group_are_not_aggregated(self):
        rows = [
            {"source_group_id": "same", "label_index": 0},
            {"source_group_id": "same", "label_index": 1},
        ]
        result = EVALUATOR.grouped_metrics(
            rows,
            [[1.0, 0.0], [0.0, 1.0]],
            self.labels,
        )
        self.assertEqual(result["status"], "not_computed")

    def test_clip_only_manifest_withholds_unverified_group_and_participant_metrics(self):
        rows = [
            {"source_group_id": "guessed-recording-a", "participant_id": "guessed-person-a", "label_index": 0},
            {"source_group_id": "guessed-recording-b", "participant_id": "guessed-person-b", "label_index": 1},
        ]
        group_result, participant_result = EVALUATOR.identity_metrics(
            rows, [[2.0, 0.0], [0.0, 2.0]], [0, 1], [0, 1],
            self.labels, "clip_only", seed=42, reps=100
        )
        self.assertIsNone(group_result)
        self.assertIsNone(participant_result)

    def test_source_recording_granularity_never_claims_participant_bootstrap(self):
        rows = [
            {"source_group_id": "recording-a", "participant_id": "person-a", "label_index": 0},
            {"source_group_id": "recording-b", "participant_id": "person-b", "label_index": 1},
        ]
        group_result, participant_result = EVALUATOR.identity_metrics(
            rows, [[2.0, 0.0], [0.0, 2.0]], [0, 1], [0, 1],
            self.labels, "source_recording", seed=42, reps=100
        )
        self.assertEqual(group_result["source_groups"], 2)
        self.assertIsNone(participant_result)

    def test_participant_granularity_uses_participant_ids_for_group_metrics(self):
        rows = []
        logits = []
        truth = []
        predictions = []
        for index in range(6):
            label_index = 0 if index < 3 else 1
            rows.append({
                "source_group_id": f"recording-{index}",
                "participant_id": f"person-{index}",
                "label_index": label_index,
            })
            vector = [2.0, 0.0] if label_index == 0 else [0.0, 2.0]
            logits.append(vector)
            truth.append(label_index)
            predictions.append(label_index)
        group_result, participant_result = EVALUATOR.identity_metrics(
            rows, logits, truth, predictions,
            self.labels, "participant_id", seed=42, reps=100
        )
        self.assertEqual(group_result["source_groups"], 6)
        self.assertEqual(group_result["grouping_field"], "participant_id")
        self.assertEqual(participant_result["status"], "computed")
        self.assertEqual(participant_result["participants"], 6)

    def test_participant_bootstrap_is_not_fabricated_without_ids(self):
        self.assertIsNone(
            EVALUATOR.participant_bootstrap(
                [{}, {}], [0, 1], [0, 1], self.labels
            )
        )


if __name__ == "__main__":
    unittest.main()
