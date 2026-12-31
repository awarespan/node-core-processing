"""
Unit tests for AWARESPAN Model Release Packaging.
"""

import tempfile
import hashlib
import zipfile
from pathlib import Path
from ml_pipeline.packaging.release_manager import ModelReleaseManager
from ml_pipeline.registry.model_registry import (
    LocalModelRegistry,
    ModelRegistryEntry,
    ModelState,
)


def test_model_release_packaging():
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        reg_path = tmp_path / "models.json"
        dist_path = tmp_path / "dist"

        # Create dummy weights file
        dummy_weights = tmp_path / "dummy_weights.pt"
        dummy_weights.write_text("DUMMY_WEIGHTS_CONTENT", encoding="utf-8")

        reg = LocalModelRegistry(registry_path=reg_path)
        artifact_hash = hashlib.sha256(dummy_weights.read_bytes()).hexdigest()
        source_manifest = tmp_path / "dataset-manifest.json"
        source_manifest.write_text('{"dataset_id":"fixture-weapon-dataset"}', encoding="utf-8")
        source_manifest_hash = hashlib.sha256(source_manifest.read_bytes()).hexdigest()
        evaluation_report = tmp_path / "evaluation-report.json"
        evaluation_report.write_text(
            '{"test_sample_count":100,"metrics":{"precision":0.93,"recall":0.92}}',
            encoding="utf-8",
        )
        evaluation_report_hash = hashlib.sha256(evaluation_report.read_bytes()).hexdigest()
        entry = ModelRegistryEntry(
            model_id="rel-model",
            version="1.0.0",
            display_name="Release Model",
            artifact_path=str(dummy_weights),
            sha256=artifact_hash,
            framework="ultralytics_yolov8",
            supported_classes=["weapon.firearm.handgun"],
            modality="visual",
            task="object_detection",
            input_requirements={},
            state=ModelState.APPROVED.value,
            license_info={"license_name": "MIT", "redistributable": True, "commercial_use": True},
            metadata={
                "deployment_eligible": True,
                "release_target": "academic_noncommercial",
                "release_evidence": {
                    "dataset_rights": [{
                        "dataset_id": "fixture-weapon-dataset",
                        "source_manifest_path": str(source_manifest),
                        "source_manifest_sha256": source_manifest_hash,
                        "authorized_for_target": True,
                        "deployment_eligible": True,
                    }],
                    "independent_evaluation": {
                        "split_locked_before_training": True,
                        "test_evaluated_once": True,
                        "source_group_disjoint": True,
                        "label_audit_passed": True,
                        "test_sample_count": 100,
                        "report_path": str(evaluation_report),
                        "report_sha256": evaluation_report_hash,
                        "metrics": {"precision": 0.93, "recall": 0.92},
                    },
                    "semantic_contract": {
                        "output_semantics": "weapon_presence_only",
                        "weapon_presence_is_not_aggression": True,
                    },
                    "uncertainty_evaluation": {"passed": True},
                    "operational_evaluation": {
                        "false_alerts_per_camera_24h": 0.5, "camera_days": 30,
                    },
                    "edge_benchmark": {
                        "target_profile": "pi5_edge", "sustained_fps": 5.1,
                        "p95_latency_ms": 180, "profile_run_hours": 4,
                    },
                    "publication_verification": {
                        "remote_artifact_verified": True,
                        "remote_artifact_sha256": artifact_hash,
                        "release_id": "fixture-release",
                        "asset_id": "fixture-asset",
                        "stable_hours": 72,
                    },
                    "owner_approval": {
                        "approved": True, "approved_by": "test-owner",
                        "approved_at": "2026-12-29T00:00:00Z", "scope": "pi5_edge",
                    },
                },
            },
        )
        assert reg.register_model(entry)

        mgr = ModelReleaseManager(registry=reg, output_dir=dist_path)
        zip_res = mgr.create_release_package(
            release_tag="v0.1.0-test",
            model_ids=["rel-model"],
            evaluation_report={"mAP50": 0.815},
        )

        assert zip_res is not None
        assert zip_res.exists()

        # Inspect zip contents
        with zipfile.ZipFile(zip_res, "r") as zf:
            files = zf.namelist()
            assert "manifest.json" in files
            assert "SHA256SUMS" in files
            assert "evaluation-report.json" in files
            assert "weights/dummy_weights.pt" in files
