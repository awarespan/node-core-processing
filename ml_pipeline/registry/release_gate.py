"""Fail-closed AWARESPAN model release gate; evaluates evidence without mutating state."""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
from typing import Any

PROPOSED_TARGETS = {
    "weapon_detection": {"precision": 0.90, "recall": 0.90},
    "human_aggression": {"balanced_accuracy": 0.90},
    "dog_threat": {"balanced_accuracy": 0.85},
    "audio_events": {"macro_f1": 0.85},
}


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_evidence_file(
    record: dict[str, Any],
    *,
    path_key: str,
    hash_key: str,
    label: str,
    root: Path,
    blockers: list[str],
) -> None:
    value = str(record.get(path_key, ""))
    expected = str(record.get(hash_key, "")).lower()
    if not value:
        blockers.append(f"{label} {path_key} is missing")
        return
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    if not path.is_file():
        blockers.append(f"{label} file does not exist: {path}")
        return
    if len(expected) != 64:
        blockers.append(f"{label} {hash_key} is missing or malformed")
        return
    if _hash(path) != expected:
        blockers.append(f"{label} SHA-256 does not match the referenced file")


def _profile(model: dict[str, Any]) -> tuple[str | None, dict[str, float]]:
    text = " ".join([
        str(model.get("model_id", "")), str(model.get("task", "")),
        " ".join(str(v) for v in model.get("supported_classes", [])),
    ]).lower()
    if "weapon" in text:
        return "weapon_detection", PROPOSED_TARGETS["weapon_detection"]
    if "dog" in text and "threat" in text:
        return "dog_threat", PROPOSED_TARGETS["dog_threat"]
    if ("human" in text or "person" in text) and any(x in text for x in ("aggression", "violence", "altercation")):
        return "human_aggression", PROPOSED_TARGETS["human_aggression"]
    if model.get("modality") in {"audio", "acoustic"} or "audio" in text:
        return "audio_events", PROPOSED_TARGETS["audio_events"]
    return None, {}


def assess_model_release(model: dict[str, Any], *, target_profile: str = "pi5_edge",
                         repo_root: Path | None = None) -> dict[str, Any]:
    blockers: list[str] = []
    meta = model.get("metadata") or {}
    evidence = meta.get("release_evidence") or {}
    target = meta.get("release_target", "academic_noncommercial")
    if target not in {"academic_noncommercial", "commercial"}:
        blockers.append("release_target must be academic_noncommercial or commercial")

    license_info = model.get("license_info") or {}
    if not license_info.get("license_name"):
        blockers.append("license_info.license_name is missing")
    if target == "commercial" and license_info.get("commercial_use") is not True:
        blockers.append("model licence does not explicitly authorize commercial use")
    if meta.get("deployment_eligible") is not True:
        blockers.append("model metadata does not explicitly mark deployment_eligible=true")

    root = repo_root or Path(__file__).resolve().parents[2]
    rights = evidence.get("dataset_rights")
    if not isinstance(rights, list) or not rights:
        blockers.append("dataset_rights must list every training/evaluation source")
    else:
        for i, source in enumerate(rights):
            prefix = f"dataset_rights[{i}]"
            if not source.get("dataset_id"):
                blockers.append(f"{prefix}.dataset_id is missing")
            if source.get("authorized_for_target") is not True:
                blockers.append(f"{prefix} is not authorized for the declared release target")
            if source.get("deployment_eligible") is not True:
                blockers.append(f"{prefix} is not deployment-eligible")
            if target == "commercial" and source.get("commercial_use_authorized") is not True:
                blockers.append(f"{prefix} does not explicitly authorize commercial use")
            _verify_evidence_file(
                source, path_key="source_manifest_path",
                hash_key="source_manifest_sha256", label=prefix,
                root=root, blockers=blockers,
            )

    artifact_value = str(model.get("artifact_path", ""))
    if not artifact_value:
        blockers.append("artifact_path is missing")
    else:
        artifact = Path(artifact_value)
        if not artifact.is_absolute():
            artifact = (repo_root or Path(__file__).resolve().parents[2]) / artifact
        if not artifact.is_file():
            blockers.append(f"model artifact does not exist: {artifact}")
        else:
            expected = str(model.get("sha256", "")).lower()
            if len(expected) != 64:
                blockers.append("model sha256 is missing or malformed")
            elif _hash(artifact) != expected:
                blockers.append("model artifact SHA-256 does not match registry")

    evaluation = evidence.get("independent_evaluation") or {}
    required_flags = {
        "split_locked_before_training": "final test split was not locked before training",
        "test_evaluated_once": "independent final test was not evaluated exactly once",
        "source_group_disjoint": "source/person/dog/event groups are not proven disjoint",
        "label_audit_passed": "label audit was not passed",
    }
    for flag, message in required_flags.items():
        if evaluation.get(flag) is not True:
            blockers.append(message)
    samples = _num(evaluation.get("test_sample_count"))
    if samples is None or samples < 1:
        blockers.append("independent test sample count is missing")
    _verify_evidence_file(
        evaluation, path_key="report_path", hash_key="report_sha256",
        label="independent evaluation report", root=root, blockers=blockers,
    )

    metric_profile, thresholds = _profile(model)
    metrics = evaluation.get("metrics") or {}
    if not metrics:
        blockers.append("independent evaluation metrics are missing")
    for metric, minimum in thresholds.items():
        value = _num(metrics.get(metric))
        if value is None:
            blockers.append(f"required metric {metric} is missing or non-finite")
        elif value < minimum:
            blockers.append(f"{metric}={value:.4f} is below proposed target {minimum:.2f}")
    if metric_profile is None:
        blockers.append("model task is not mapped to a documented AWARESPAN release metric profile")

    semantics = evidence.get("semantic_contract") or {}
    semantic_requirements = {
        "weapon_detection": {
            "output_semantics": "weapon_presence_only",
            "weapon_presence_is_not_aggression": True,
        },
        "human_aggression": {
            "temporal_behaviour_evaluated": True,
            "person_presence_is_not_aggression": True,
            "pose_or_expression_alone_is_insufficient": True,
        },
        "dog_threat": {
            "temporal_threat_behaviour_evaluated": True,
            "dog_presence_is_not_threat": True,
            "fear_growling_or_barking_alone_is_insufficient": True,
            "pre_bite_or_action_sequence_evidence": True,
        },
        "audio_events": {
            "sound_event_presence_is_not_threat": True,
        },
    }
    if metric_profile is not None:
        for key, required in semantic_requirements[metric_profile].items():
            if semantics.get(key) != required:
                blockers.append(
                    f"semantic contract {key} must be {required!r} for {metric_profile}"
                )

    if (evidence.get("uncertainty_evaluation") or {}).get("passed") is not True:
        blockers.append("uncertainty/abstention behaviour has not passed evaluation")

    operational = evidence.get("operational_evaluation") or {}
    false_alerts = _num(operational.get("false_alerts_per_camera_24h"))
    camera_days = _num(operational.get("camera_days"))
    if false_alerts is None or camera_days is None or camera_days <= 0:
        blockers.append("false-alert rate requires measured camera-day evidence")
    elif false_alerts > 1.0:
        blockers.append(f"false alerts per camera per 24h={false_alerts:.3f} exceeds proposed limit 1.0")

    edge = evidence.get("edge_benchmark") or {}
    if edge.get("target_profile") != target_profile:
        blockers.append(f"edge benchmark does not match target profile {target_profile}")
    latency = _num(edge.get("p95_latency_ms"))
    if latency is None or latency <= 0:
        blockers.append("edge p95 latency measurement is missing")
    fps = _num(edge.get("sustained_fps"))
    if target_profile == "pi5_edge" and (fps is None or fps < 5.0):
        blockers.append("Pi sustained visual processing is below proposed target 5 FPS")
    duration = _num(edge.get("profile_run_hours"))
    if duration is None or duration <= 0:
        blockers.append("edge benchmark duration is missing")

    publication = evidence.get("publication_verification") or {}
    if publication.get("remote_artifact_verified") is not True:
        blockers.append("remote registry artifact has not been independently verified")
    if publication.get("remote_artifact_sha256") != model.get("sha256"):
        blockers.append("remote registry artifact checksum does not match model SHA-256")
    if not publication.get("release_id") or not publication.get("asset_id"):
        blockers.append("remote release ID or asset ID is missing")
    stable = _num(publication.get("stable_hours"))
    if stable is None or stable < 72.0:
        blockers.append("artifact publication has not been verified stable for 72 hours")

    approval = evidence.get("owner_approval") or {}
    if approval.get("approved") is not True:
        blockers.append("explicit owner approval is missing")
    if not approval.get("approved_by") or not approval.get("approved_at"):
        blockers.append("owner approval identity/timestamp is incomplete")
    if approval.get("scope") not in {target_profile, "*"}:
        blockers.append("owner approval does not cover the requested deployment profile")

    return {"ready": not blockers, "model_id": model.get("model_id"),
            "version": model.get("version"), "target_profile": target_profile,
            "release_target": target, "metric_profile": metric_profile, "blockers": blockers}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=Path(__file__).with_name("models.json"))
    parser.add_argument("--target-profile", default="pi5_edge")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.registry.read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parents[2]
    results = [assess_model_release(item, target_profile=args.target_profile, repo_root=root)
               for item in data.get("models", {}).values()]
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for result in results:
            print(f"{'READY' if result['ready'] else 'BLOCKED'} {result.get('model_id')}:{result.get('version')}")
            for blocker in result["blockers"]:
                print(f"  - {blocker}")
    return 0 if results and all(item["ready"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
