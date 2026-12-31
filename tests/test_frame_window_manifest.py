import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

from ml_pipeline.training.frame_window_manifest import (
    build_manifest,
    build_window_rows,
    read_segments,
)


class FrameWindowManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.video = self.root / "source.mp4"
        self.video.write_bytes(b"synthetic-source-video")
        self.digest = hashlib.sha256(self.video.read_bytes()).hexdigest()
        self.segments_path = self.root / "segments.csv"
        self.authorization_path = self.root / "authorization.json"
        self.authorization = {
            "source_id": "dvd-fixture",
            "dataset_doi": "10.0000/dvd-fixture",
            "dataset_version": "1",
            "dataset_license_spdx": "NOASSERTION",
            "rights_status": "verified",
            "file_manifest_verified": True,
            "media_checksums_verified": True,
            "evaluation_authorized": True,
            "owner_research_authorized": True,
            "commercial_use_authorized": False,
            "variant": "official-original",
            "group_unit": "source_recording",
        }
        self.authorization_path.write_text(__import__("json").dumps(self.authorization))
        self.fields = [
            "source_id", "source_video_id", "path", "sha256", "split",
            "variant", "video_duration_ms", "segment_start_ms",
            "segment_end_ms", "segment_label", "participant_id",
            "context", "event_type",
        ]

    def tearDown(self):
        self.temp.cleanup()

    def rows(self):
        base = {
            "source_id": "dvd-fixture",
            "source_video_id": "video-001",
            "path": "source.mp4",
            "sha256": self.digest,
            "split": "external_test",
            "variant": "official-original",
            "video_duration_ms": "8000",
            "participant_id": "",
            "context": "cctv",
        }
        return [
            {**base, "segment_start_ms": "0", "segment_end_ms": "2000",
             "segment_label": "non_violent", "event_type": ""},
            {**base, "segment_start_ms": "2000", "segment_end_ms": "4000",
             "segment_label": "physical_aggression", "event_type": "fight"},
            {**base, "segment_start_ms": "4000", "segment_end_ms": "6000",
             "segment_label": "non_violent", "event_type": ""},
            {**base, "segment_start_ms": "6000", "segment_end_ms": "8000",
             "segment_label": "non_violent", "event_type": ""},
        ]

    def write_rows(self, rows):
        with self.segments_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.fields)
            writer.writeheader()
            writer.writerows(rows)

    def read_video(self):
        return read_segments(
            self.segments_path, self.root, "dvd-fixture", "official-original"
        )

    def test_emits_physical_aggression_and_nonviolent_windows(self):
        self.write_rows(self.rows())
        videos = self.read_video()
        output, counts = build_window_rows(videos, window_ms=4000, stride_ms=2000)
        self.assertEqual(
            [row["label"] for row in output],
            ["violent", "violent", "non-violent"],
        )
        self.assertEqual(len({row["source_group_id"] for row in output}), 1)
        self.assertEqual(len({row["sha256"] for row in output}), 1)
        self.assertEqual(output[0]["start_ms"], "0")
        self.assertEqual(output[0]["end_ms"], "4000")
        self.assertIn("fight", output[0]["event_types"])
        self.assertEqual(counts["emitted_violent"], 2)
        self.assertEqual(counts["emitted_non-violent"], 1)

    def test_other_violence_is_excluded_not_relabeled_negative(self):
        rows = self.rows()
        rows[1]["segment_label"] = "other_violence"
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "both violent and non-violent classes"):
            build_window_rows(self.read_video(), 4000, 2000)

    def test_uncertain_windows_are_excluded(self):
        rows = self.rows()
        rows[1]["segment_label"] = "uncertain"
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "both violent and non-violent classes"):
            build_window_rows(self.read_video(), 4000, 2000)

    def test_annotation_gaps_are_excluded(self):
        rows = self.rows()
        # Leave a short unannotated interval at the beginning. This removes
        # the first candidate window while retaining fully labelled violent
        # and non-violent windows later in the official test video.
        rows[0]["segment_end_ms"] = "1500"
        self.write_rows(rows)
        output, counts = build_window_rows(self.read_video(), 4000, 2000)
        self.assertGreater(counts["incomplete_annotation_coverage"], 0)
        self.assertEqual({row["label"] for row in output}, {"violent", "non-violent"})

    def test_single_class_external_test_is_rejected(self):
        rows = self.rows()
        rows[0]["segment_label"] = "non_violent"
        rows[1]["segment_label"] = "non_violent"
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "both violent and non-violent classes"):
            build_window_rows(self.read_video(), 4000, 2000)

    def test_overlapping_segments_are_rejected(self):
        rows = self.rows()
        rows[1]["segment_start_ms"] = "1500"
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "Overlapping annotation segments"):
            self.read_video()

    def test_non_test_split_is_rejected(self):
        rows = self.rows()
        rows[0]["split"] = "train"
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "external_test"):
            self.read_video()

    def test_variant_mismatch_is_rejected(self):
        self.write_rows(self.rows())
        with self.assertRaisesRegex(ValueError, "Unexpected media variant"):
            read_segments(
                self.segments_path, self.root, "dvd-fixture", "blurred"
            )

    def test_sha_mismatch_is_rejected(self):
        rows = self.rows()
        rows[0]["sha256"] = "0" * 64
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.read_video()

    def test_repeated_segments_hash_source_video_only_once(self):
        from unittest.mock import patch
        from ml_pipeline.training import frame_window_manifest as module
        self.write_rows(self.rows())
        real_hash = module.sha256_file
        calls = []
        def counted(path):
            calls.append(path)
            return real_hash(path)
        with patch.object(module, "sha256_file", side_effect=counted):
            videos = self.read_video()
        self.assertEqual(len(videos), 1)
        self.assertEqual(len(calls), 1)

    def test_same_video_content_cannot_be_assigned_multiple_source_video_ids(self):
        rows = self.rows()
        duplicate = dict(rows[0])
        duplicate["source_video_id"] = "video-duplicate-id"
        duplicate["segment_start_ms"] = "0"
        duplicate["segment_end_ms"] = "2000"
        self.write_rows(rows + [duplicate])
        with self.assertRaisesRegex(ValueError, "assigned multiple IDs"):
            read_segments(
                self.segments_path, self.root, "dvd-fixture", "official-original"
            )

    def test_metadata_inconsistency_for_same_video_is_rejected(self):
        rows = self.rows()
        rows[1]["participant_id"] = "different-person"
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "Inconsistent participant_id"):
            self.read_video()

    def test_manifest_builder_blocks_unverified_source_rights_before_processing(self):
        self.write_rows(self.rows())
        authorization = dict(self.authorization)
        authorization["file_manifest_verified"] = False
        self.authorization_path.write_text(__import__("json").dumps(authorization))
        with self.assertRaisesRegex(ValueError, "file manifest"):
            build_manifest(
                self.segments_path, self.root, self.root / "blocked.csv",
                self.root / "blocked.json", self.authorization_path,
                "dvd-fixture", "official-original", 4000, 2000
            )
        self.assertFalse((self.root / "blocked.csv").exists())
        self.assertFalse((self.root / "blocked.json").exists())

    def test_actual_dvd_access_manifest_remains_blocked(self):
        dvd_manifest = (
            Path(__file__).resolve().parents[1]
            / "datasets"
            / "access_reviews"
            / "dvd_2025_access_review.json"
        )
        with self.assertRaisesRegex(ValueError, "not been fully verified"):
            build_manifest(
                self.segments_path,
                self.root,
                self.root / "dvd-blocked.csv",
                self.root / "dvd-blocked.json",
                dvd_manifest,
                "dvd_2025",
                "unverified",
                4000,
                2000,
            )
        self.assertFalse((self.root / "dvd-blocked.csv").exists())
        self.assertFalse((self.root / "dvd-blocked.json").exists())

    def test_manifest_builder_requires_recording_level_or_participant_grouping(self):
        self.write_rows(self.rows())
        authorization = dict(self.authorization)
        authorization["group_unit"] = "clip_only"
        self.authorization_path.write_text(__import__("json").dumps(authorization))
        with self.assertRaisesRegex(ValueError, "require verified"):
            build_manifest(
                self.segments_path, self.root, self.root / "blocked.csv",
                self.root / "blocked.json", self.authorization_path,
                "dvd-fixture", "official-original", 4000, 2000
            )

    def test_manifest_builder_creates_report_without_authorizing_evaluation(self):
        self.write_rows(self.rows())
        output = self.root / "out.csv"
        report = self.root / "report.json"
        result = build_manifest(
            self.segments_path, self.root, output, report, self.authorization_path,
            "dvd-fixture", "official-original", 4000, 2000
        )
        self.assertTrue(output.is_file())
        self.assertTrue(report.is_file())
        self.assertFalse(result["evaluation_authorized"])
        self.assertFalse(result["training_performed"])
        self.assertEqual(result["window_count"], 3)
        with output.open(newline="", encoding="utf-8") as stream:
            generated = list(csv.DictReader(stream))
        self.assertEqual({row["split"] for row in generated}, {"external_test"})
        self.assertEqual({row["source_group_id"] for row in generated}, {"video-001"})


if __name__ == "__main__":
    unittest.main()
