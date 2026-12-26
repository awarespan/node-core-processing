"""Audit frozen PRS dog manifests without decoding or copying video."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

ACTIVE_SPLITS = {"train", "dev", "val", "test"}
GROUP_COLUMNS = {
    "dog_behavior": ("dog_id", "source_video_id"),
    "interaction": ("dog_id", "person_id", "source_video_id"),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"Manifest has no header: {path}")
        return [dict(row) for row in reader], list(reader.fieldnames)


def get_column(fields: Sequence[str], candidates: Sequence[str]) -> str | None:
    lookup = {value.lower(): value for value in fields}
    return next((lookup[name] for name in candidates if name in lookup), None)


def is_valid(row: Mapping[str, str], column: str) -> bool:
    return (row.get(column) or "").strip().lower() in {"1", "true", "yes", "valid"}


def audit_manifest(path: Path, dataset_kind: str, video_root: Path | None = None) -> dict[str, Any]:
    if dataset_kind not in GROUP_COLUMNS:
        raise ValueError(f"Unsupported dataset kind: {dataset_kind}")
    rows, fields = read_manifest(path)
    split_col = get_column(fields, ("split",))
    valid_col = get_column(fields, ("valid", "is_valid"))
    label_col = get_column(fields, ("behavior_label", "interaction", "label", "class", "action"))
    notes_col = get_column(fields, ("notes", "source_notes", "rights_notes"))
    path_col = get_column(fields, ("video_path", "relative_path", "path", "clip_path", "filename"))
    if not split_col or not valid_col or not label_col:
        raise ValueError(f"{path}: required split/valid/label columns missing")

    valid_rows = [row for row in rows if is_valid(row, valid_col)]
    invalid_rows = [row for row in rows if not is_valid(row, valid_col)]
    excluded_rows = [row for row in rows if (row.get(split_col) or "").strip().lower() == "excluded"]
    active_rows = [
        row for row in valid_rows
        if (row.get(split_col) or "").strip().lower() in ACTIVE_SPLITS
    ]
    split_counts = Counter((row.get(split_col) or "").strip().lower() for row in active_rows)
    label_counts = Counter((row.get(label_col) or "").strip() for row in valid_rows)
    by_split_labels = {
        split: dict(Counter(
            (row.get(label_col) or "").strip()
            for row in active_rows
            if (row.get(split_col) or "").strip().lower() == split
        ))
        for split in sorted(ACTIVE_SPLITS)
        if any((row.get(split_col) or "").strip().lower() == split for row in active_rows)
    }

    group_report: dict[str, Any] = {}
    any_overlap = False
    for group_name in GROUP_COLUMNS[dataset_kind]:
        column = get_column(fields, (group_name,))
        if column is None:
            group_report[group_name] = {"status": "column_missing"}
            continue
        split_by_id: dict[str, set[str]] = defaultdict(set)
        active_ids: set[str] = set()
        excluded_ids: set[str] = set()
        for row in active_rows:
            value = (row.get(column) or "").strip()
            split = (row.get(split_col) or "").strip().lower()
            if value and split in ACTIVE_SPLITS:
                split_by_id[value].add(split)
                active_ids.add(value)
        for row in excluded_rows:
            value = (row.get(column) or "").strip()
            if value:
                excluded_ids.add(value)
        overlaps = [value for value, splits in split_by_id.items() if len(splits) > 1]
        any_overlap = any_overlap or bool(overlaps)
        group_report[group_name] = {
            "unique_active_ids": len(split_by_id),
            "active_ids_shared_across_splits": len(overlaps),
            "excluded_ids_also_in_active_splits": len(excluded_ids & active_ids),
            "status": "overlap" if overlaps else "disjoint",
        }

    source_note_coverage = None
    if notes_col:
        source_note_coverage = {
            "valid_rows_with_notes": sum(bool((row.get(notes_col) or "").strip()) for row in valid_rows),
            "valid_rows_without_notes": sum(not bool((row.get(notes_col) or "").strip()) for row in valid_rows),
        }

    video_coverage = None
    if video_root is not None and path_col:
        root = video_root.resolve(strict=True)
        present = unsafe = 0
        for row in valid_rows:
            raw = (row.get(path_col) or "").strip()
            relative = Path(raw)
            if not raw or relative.is_absolute() or ".." in relative.parts:
                unsafe += 1
                continue
            candidate = root
            for component in relative.parts:
                candidate = candidate / component
                if candidate.is_symlink():
                    unsafe += 1
                    break
            else:
                try:
                    resolved = candidate.resolve(strict=True)
                except FileNotFoundError:
                    continue
                if root in resolved.parents and resolved.is_file():
                    present += 1
                else:
                    unsafe += 1
        video_coverage = {
            "path_column": path_col,
            "local_files_present": present,
            "valid_rows": len(valid_rows),
            "unsafe_paths": unsafe,
        }

    return {
        "manifest_name": path.name,
        "manifest_sha256": sha256_file(path),
        "dataset_kind": dataset_kind,
        "total_rows": len(rows),
        "valid_rows": len(valid_rows),
        "invalid_rows": len(invalid_rows),
        "active_rows": len(active_rows),
        "excluded_rows": len(excluded_rows),
        "active_split_counts": dict(split_counts),
        "valid_label_counts": dict(label_counts),
        "active_label_counts_by_split": by_split_labels,
        "group_leakage": group_report,
        "active_group_overlap_detected": any_overlap,
        "source_note_coverage": source_note_coverage,
        "local_video_file_coverage": video_coverage,
        "rights_boundary": (
            "CC BY 4.0 applies to annotation/manifest material where stated. "
            "Each excerpted video retains its original source/platform licence; "
            "this audit does not grant redistribution or deployment rights."
        ),
    }


def audit_prs_manifests(
    dog_manifest: Path, interaction_manifest: Path, video_root: Path | None = None
) -> dict[str, Any]:
    return {
        "status": "prs_manifest_audit_completed",
        "dog_only": audit_manifest(dog_manifest, "dog_behavior", video_root),
        "dog_human_interaction": audit_manifest(interaction_manifest, "interaction", video_root),
        "interpretation": [
            "Excluded rows are reported separately and are not active model splits.",
            "Group leakage is checked only across valid train/dev/val/test rows.",
            "These PRS manifests contain ordinary behaviour and benign interaction labels, not aggression/threat labels.",
            "Split integrity does not override original video copyrights or source-platform terms.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dog-manifest", required=True)
    parser.add_argument("--interaction-manifest", required=True)
    parser.add_argument("--video-root")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    result = audit_prs_manifests(
        Path(args.dog_manifest),
        Path(args.interaction_manifest),
        Path(args.video_root) if args.video_root else None,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
