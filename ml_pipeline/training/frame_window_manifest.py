"""Build locked external-test windows from reviewed contiguous annotation segments.

Metadata-only: no download, video decoding, relabelling or model training.
A source-specific converter must reduce the native annotation format to the
segment CSV schema described in docs/HUMAN_EXTERNAL_SOURCE_ACQUISITION.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

REQUIRED = {
    "source_id", "source_video_id", "path", "sha256", "split", "variant",
    "video_duration_ms", "segment_start_ms", "segment_end_ms", "segment_label",
}
SEGMENT_LABELS = {"physical_aggression", "non_violent", "other_violence", "uncertain"}
OUTPUT_FIELDS = [
    "path", "label", "source_id", "split", "variant", "sha256", "clip_id",
    "source_group_id", "participant_id", "start_ms", "end_ms", "context", "event_types",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_media_path(root: Path, relative: str) -> Path:
    rel = Path(relative)
    if rel.is_absolute() or not relative.strip() or ".." in rel.parts:
        raise ValueError(f"Unsafe video path: {relative!r}")
    resolved_root = root.resolve(strict=True)
    current = resolved_root
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Symlink video paths are not allowed: {relative}")
    resolved = current.resolve(strict=True)
    if resolved_root not in resolved.parents or not resolved.is_file():
        raise ValueError(f"Video path escapes root or is not a file: {relative}")
    if resolved.suffix.lower() not in {".mp4", ".mov", ".avi", ".mkv"}:
        raise ValueError(f"Unsupported video extension: {relative}")
    return resolved


def _int_field(row: dict[str, str], key: str, line_number: int) -> int:
    try:
        return int(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer {key} at line {line_number}") from exc


def read_segments(
    csv_path: Path,
    root: Path,
    expected_source_id: str,
    expected_variant: str,
) -> dict[str, dict[str, Any]]:
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Segment CSV missing columns: {sorted(missing)}")
        raw_rows = list(reader)
    if not raw_rows:
        raise ValueError("Segment annotation CSV is empty")

    videos: dict[str, dict[str, Any]] = {}
    video_id_by_hash: dict[str, str] = {}
    media_hash_by_path: dict[Path, str] = {}
    for line_number, row in enumerate(raw_rows, 2):
        row = {key: (value or "").strip() for key, value in row.items()}
        if row["source_id"] != expected_source_id:
            raise ValueError(f"Unexpected source ID at line {line_number}")
        if row["split"] != "external_test":
            raise ValueError(f"Only official external_test rows are accepted (line {line_number})")
        if row["variant"] != expected_variant:
            raise ValueError(f"Unexpected media variant at line {line_number}")
        if row["segment_label"] not in SEGMENT_LABELS:
            raise ValueError(f"Unrecognized segment label at line {line_number}")
        video_id = row["source_video_id"]
        if not video_id:
            raise ValueError(f"Missing source_video_id at line {line_number}")

        media_path = safe_media_path(root, row["path"])
        digest = row["sha256"].lower()
        actual_digest = media_hash_by_path.get(media_path)
        if actual_digest is None:
            actual_digest = sha256_file(media_path)
            media_hash_by_path[media_path] = actual_digest
        if len(digest) != 64 or actual_digest != digest:
            raise ValueError(f"Source media SHA-256 mismatch at line {line_number}")
        previous_video_id = video_id_by_hash.get(digest)
        if previous_video_id is not None and previous_video_id != video_id:
            raise ValueError(
                f"Same source-video content is assigned multiple IDs: "
                f"{previous_video_id} and {video_id}"
            )
        video_id_by_hash[digest] = video_id
        duration = _int_field(row, "video_duration_ms", line_number)
        start = _int_field(row, "segment_start_ms", line_number)
        end = _int_field(row, "segment_end_ms", line_number)
        if duration <= 0 or start < 0 or end <= start or end > duration:
            raise ValueError(f"Invalid segment/video interval at line {line_number}")

        participant = row.get("participant_id", "").strip()
        metadata = {
            "source_id": row["source_id"],
            "source_video_id": video_id,
            "path": row["path"],
            "sha256": digest,
            "split": row["split"],
            "variant": row["variant"],
            "video_duration_ms": duration,
            "participant_id": participant,
            "context": row.get("context", "").strip(),
        }
        if video_id not in videos:
            videos[video_id] = {**metadata, "segments": []}
        existing = videos[video_id]
        for field, value in metadata.items():
            if existing[field] != value:
                raise ValueError(f"Inconsistent {field} metadata for source video {video_id}")
        existing["segments"].append({
            "start_ms": start,
            "end_ms": end,
            "label": row["segment_label"],
            "event_type": row.get("event_type", "").strip(),
        })

    for video_id, video in videos.items():
        video["segments"].sort(key=lambda item: (item["start_ms"], item["end_ms"]))
        previous_end = -1
        for segment in video["segments"]:
            if segment["start_ms"] < previous_end:
                raise ValueError(f"Overlapping annotation segments for {video_id}")
            previous_end = segment["end_ms"]
    return videos


def window_coverage(
    segments: list[dict[str, Any]], start_ms: int, end_ms: int
) -> tuple[bool, list[dict[str, Any]]]:
    relevant = [
        segment for segment in segments
        if segment["start_ms"] < end_ms and segment["end_ms"] > start_ms
    ]
    cursor = start_ms
    for segment in relevant:
        clipped_start = max(start_ms, segment["start_ms"])
        clipped_end = min(end_ms, segment["end_ms"])
        if clipped_start > cursor:
            return False, relevant
        cursor = max(cursor, clipped_end)
    return cursor >= end_ms, relevant


def build_window_rows(
    videos: dict[str, dict[str, Any]],
    window_ms: int = 4000,
    stride_ms: int = 2000,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    if (
        isinstance(window_ms, bool) or isinstance(stride_ms, bool)
        or not isinstance(window_ms, int) or not isinstance(stride_ms, int)
        or window_ms <= 0 or stride_ms <= 0
    ):
        raise ValueError("Window and stride must be positive integer milliseconds")

    output: list[dict[str, str]] = []
    counts: dict[str, int] = defaultdict(int)
    for video_id in sorted(videos):
        video = videos[video_id]
        duration = video["video_duration_ms"]
        for start in range(0, duration - window_ms + 1, stride_ms):
            end = start + window_ms
            covered, relevant = window_coverage(video["segments"], start, end)
            if not covered:
                counts["incomplete_annotation_coverage"] += 1
                continue
            labels = {segment["label"] for segment in relevant}
            if "uncertain" in labels:
                counts["uncertain_window"] += 1
                continue
            if "other_violence" in labels:
                counts["other_or_mixed_violence"] += 1
                continue
            if "physical_aggression" in labels:
                label = "violent"
            elif labels == {"non_violent"}:
                label = "non-violent"
            else:
                counts["unmapped_or_ambiguous_label"] += 1
                continue
            event_types = sorted({
                segment["event_type"] for segment in relevant if segment["event_type"]
            })
            output.append({
                "path": video["path"],
                "label": label,
                "source_id": video["source_id"],
                "split": "external_test",
                "variant": video["variant"],
                "sha256": video["sha256"],
                "clip_id": f"{video_id}__{start:010d}_{end:010d}",
                "source_group_id": video_id,
                "participant_id": video["participant_id"],
                "start_ms": str(start),
                "end_ms": str(end),
                "context": video["context"],
                "event_types": "|".join(event_types),
            })
            counts[f"emitted_{label}"] += 1
    if not output:
        raise ValueError("No fully annotated, unambiguous external windows were emitted")
    emitted_labels = {row["label"] for row in output}
    if emitted_labels != {"violent", "non-violent"}:
        raise ValueError(
            "External test windows must contain both violent and non-violent classes "
            "after all exclusions"
        )
    return output, dict(counts)


def build_manifest(
    segments_csv: Path,
    root: Path,
    output_csv: Path,
    report_json: Path,
    source_authorization_json: Path,
    expected_source_id: str,
    expected_variant: str,
    window_ms: int,
    stride_ms: int,
) -> dict[str, Any]:
    if output_csv.exists() or output_csv.is_symlink():
        raise FileExistsError(f"Output manifest already exists: {output_csv}")
    if report_json.exists() or report_json.is_symlink():
        raise FileExistsError(f"Output report already exists: {report_json}")
    try:
        authorization = json.loads(source_authorization_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read source authorization manifest: {exc}") from exc
    from .external_video_evaluation import validate_source_authorization
    validate_source_authorization(authorization, expected_source_id)
    if authorization["variant"] != expected_variant:
        raise ValueError("Requested media variant does not match source authorization")
    if authorization["group_unit"] not in {"source_recording", "participant_id"}:
        raise ValueError("Temporal source windows require verified source_recording or participant_id grouping")
    videos = read_segments(segments_csv, root, expected_source_id, expected_variant)
    rows, counts = build_window_rows(videos, window_ms, stride_ms)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    report_json.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "status": "external_test_window_manifest_built",
        "evaluation_authorized": False,
        "training_performed": False,
        "source_id": expected_source_id,
        "variant": expected_variant,
        "source_rights": {
            "dataset_doi": authorization["dataset_doi"],
            "dataset_version": authorization["dataset_version"],
            "dataset_license_spdx": authorization["dataset_license_spdx"],
            "group_unit": authorization["group_unit"],
        },
        "source_video_count": len(videos),
        "input_segment_count": sum(len(video["segments"]) for video in videos.values()),
        "window_ms": window_ms,
        "stride_ms": stride_ms,
        "counts": counts,
        "window_count": len(rows),
        "manifest_sha256": sha256_file(output_csv),
        "label_policy": {
            "physical_aggression": "violent",
            "non_violent": "non-violent",
            "other_violence": "excluded, never treated as ordinary/non-violent",
            "uncertain": "excluded",
            "incomplete_coverage": "excluded",
        },
        "grouping": "all windows from the same source_video_id retain one source_group_id",
        "note": "Metadata-only window builder; requires an official rights-cleared annotation conversion before any inference.",
    }
    report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments-csv", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--source-authorization-json", type=Path, required=True)
    parser.add_argument("--expected-source-id", required=True)
    parser.add_argument("--expected-variant", required=True)
    parser.add_argument("--window-ms", type=int, default=4000)
    parser.add_argument("--stride-ms", type=int, default=2000)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = build_manifest(
        args.segments_csv, args.dataset_root, args.output_csv, args.report_json,
        args.source_authorization_json, args.expected_source_id, args.expected_variant,
        args.window_ms, args.stride_ms,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
