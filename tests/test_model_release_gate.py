import hashlib
from pathlib import Path

from ml_pipeline.registry.model_registry import LocalModelRegistry, ModelRegistryEntry, ModelState
from ml_pipeline.registry.release_gate import assess_model_release


def ready_weapon(tmp_path: Path) -> dict:
    artifact = tmp_path / "weapon.pt"
    artifact.write_bytes(b"test-only-weights")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    manifest = tmp_path / "weapon-manifest.json"
    manifest.write_text('{"dataset_id":"fixture-weapon-data"}')
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    report = tmp_path / "evaluation-report.json"
    report.write_text('{"test_sample_count":200,"metrics":{"precision":0.93,"recall":0.92}}')
    report_hash = hashlib.sha256(report.read_bytes()).hexdigest()
    return {
        "model_id": "awarespan-weapon-detector",
        "version": "test",
        "display_name": "Fixture weapon detector",
        "artifact_path": str(artifact),
        "sha256": digest,
        "framework": "test",
        "supported_classes": ["weapon.firearm.handgun", "weapon.edged.knife"],
        "modality": "visual",
        "task": "object_detection",
        "input_requirements": {"resolution": [640, 640]},
        "license_info": {"license_name": "Test License", "commercial_use": False},
        "metadata": {
            "deployment_eligible": True,
            "release_target": "academic_noncommercial",
            "release_evidence": {
                "dataset_rights": [{
                    "dataset_id": "fixture-weapon-data",
                    "source_manifest_path": str(manifest),
                    "source_manifest_sha256": manifest_hash,
                    "authorized_for_target": True,
                    "deployment_eligible": True,
                }],
                "independent_evaluation": {
                    "split_locked_before_training": True,
                    "test_evaluated_once": True,
                    "source_group_disjoint": True,
                    "label_audit_passed": True,
                    "test_sample_count": 200,
                    "report_path": str(report),
                    "report_sha256": report_hash,
                    "metrics": {"precision": 0.93, "recall": 0.92},
                },
                "semantic_contract": {
                    "output_semantics": "weapon_presence_only",
                    "weapon_presence_is_not_aggression": True,
                },
                "uncertainty_evaluation": {"passed": True},
                "operational_evaluation": {
                    "false_alerts_per_camera_24h": 0.5,
                    "camera_days": 30,
                },
                "edge_benchmark": {
                    "target_profile": "pi5_edge",
                    "sustained_fps": 5.2,
                    "p95_latency_ms": 180,
                    "profile_run_hours": 4,
                },
                "publication_verification": {
                    "remote_artifact_verified": True,
                    "remote_artifact_sha256": digest,
                    "release_id": "release-test",
                    "asset_id": "asset-test",
                    "stable_hours": 72,
                },
                "owner_approval": {
                    "approved": True,
                    "approved_by": "owner",
                    "approved_at": "2026-12-29T00:00:00Z",
                    "scope": "pi5_edge",
                },
            },
        },
    }


def test_fully_qualified_weapon_candidate_passes(tmp_path):
    result = assess_model_release(ready_weapon(tmp_path), repo_root=tmp_path)
    assert result["ready"] is True
    assert result["blockers"] == []
    assert result["metric_profile"] == "weapon_detection"


def test_weapon_recall_below_proposed_target_blocks(tmp_path):
    model = ready_weapon(tmp_path)
    model["metadata"]["release_evidence"]["independent_evaluation"]["metrics"]["recall"] = 0.899
    result = assess_model_release(model, repo_root=tmp_path)
    assert any("recall=" in reason and "below proposed target 0.90" in reason for reason in result["blockers"])


def test_research_only_dataset_blocks_promotion(tmp_path):
    model = ready_weapon(tmp_path)
    model["metadata"]["release_evidence"]["dataset_rights"][0]["deployment_eligible"] = False
    result = assess_model_release(model, repo_root=tmp_path)
    assert any("not deployment-eligible" in reason for reason in result["blockers"])


def test_missing_independent_test_and_owner_approval_block(tmp_path):
    model = ready_weapon(tmp_path)
    evidence = model["metadata"]["release_evidence"]
    evidence["independent_evaluation"]["test_evaluated_once"] = False
    evidence["owner_approval"]["approved"] = False
    result = assess_model_release(model, repo_root=tmp_path)
    assert any("final test was not evaluated exactly once" in reason for reason in result["blockers"])
    assert any("explicit owner approval is missing" in reason for reason in result["blockers"])


def test_artifact_checksum_mismatch_blocks(tmp_path):
    model = ready_weapon(tmp_path)
    model["sha256"] = "0" * 64
    result = assess_model_release(model, repo_root=tmp_path)
    assert any("SHA-256 does not match" in reason for reason in result["blockers"])


def test_commercial_release_requires_commercial_rights(tmp_path):
    model = ready_weapon(tmp_path)
    model["metadata"]["release_target"] = "commercial"
    result = assess_model_release(model, repo_root=tmp_path)
    assert any("does not explicitly authorize commercial use" in reason for reason in result["blockers"])


def test_pi_fps_and_72_hour_artifact_stability_are_mandatory(tmp_path):
    model = ready_weapon(tmp_path)
    evidence = model["metadata"]["release_evidence"]
    evidence["edge_benchmark"]["sustained_fps"] = 4.9
    evidence["publication_verification"]["stable_hours"] = 71.9
    result = assess_model_release(model, repo_root=tmp_path)
    assert any("below proposed target 5 FPS" in reason for reason in result["blockers"])
    assert any("stable for 72 hours" in reason for reason in result["blockers"])


def test_registry_refuses_direct_approval_without_gate(tmp_path):
    model = ready_weapon(tmp_path)
    model["metadata"] = {}
    model["state"] = ModelState.APPROVED.value
    entry = ModelRegistryEntry(**model)
    registry = LocalModelRegistry(tmp_path / "registry.json")
    assert registry.register_model(entry) is False


def test_registry_accepts_transition_only_with_complete_gate(tmp_path):
    model = ready_weapon(tmp_path)
    model["state"] = ModelState.EVALUATED.value
    entry = ModelRegistryEntry(**model)
    registry = LocalModelRegistry(tmp_path / "registry.json")
    assert registry.register_model(entry) is True
    assert registry.transition_state(entry.model_id, entry.version, ModelState.APPROVED, "evidence reviewed")
    assert registry.transition_state(entry.model_id, entry.version, ModelState.DEPLOYED, "release approved")


def test_source_manifest_hash_is_verified_against_file(tmp_path):
    model = ready_weapon(tmp_path)
    source = model["metadata"]["release_evidence"]["dataset_rights"][0]
    source["source_manifest_sha256"] = "0" * 64
    result = assess_model_release(model, repo_root=tmp_path)
    assert any("dataset_rights[0] SHA-256 does not match" in reason for reason in result["blockers"])


def test_evaluation_report_hash_is_verified_against_file(tmp_path):
    model = ready_weapon(tmp_path)
    evaluation = model["metadata"]["release_evidence"]["independent_evaluation"]
    evaluation["report_sha256"] = "0" * 64
    result = assess_model_release(model, repo_root=tmp_path)
    assert any("independent evaluation report SHA-256 does not match" in reason for reason in result["blockers"])


def test_dog_presence_or_barking_only_cannot_pass_dog_threat_release(tmp_path):
    model = ready_weapon(tmp_path)
    model["model_id"] = "awarespan-dog-threat-model"
    model["task"] = "temporal_behaviour"
    model["supported_classes"] = ["dog.presence", "dog.threat"]
    evidence = model["metadata"]["release_evidence"]
    evidence["independent_evaluation"]["metrics"] = {"balanced_accuracy": 0.90}
    evidence["semantic_contract"] = {
        "temporal_threat_behaviour_evaluated": True,
        "dog_presence_is_not_threat": False,
        "fear_growling_or_barking_alone_is_insufficient": False,
        "pre_bite_or_action_sequence_evidence": False,
    }
    result = assess_model_release(model, repo_root=tmp_path)
    assert any("dog_presence_is_not_threat" in reason for reason in result["blockers"])
    assert any("fear_growling_or_barking_alone_is_insufficient" in reason for reason in result["blockers"])
    assert any("pre_bite_or_action_sequence_evidence" in reason for reason in result["blockers"])
