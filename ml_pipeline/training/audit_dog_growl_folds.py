"""Reproduce dog-disjoint split and out-of-fold metrics from archived growl reports.

This audits completed reports only. It does not load audio/checkpoints, train,
re-score media, or claim that growl recognition is aggression detection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

DOG_PLAY_PANT_ARCHIVE_MD5 = "655f4ea80ebdc1c2cd5ac0c7eee4b5d3"


def _validate_report(report: dict[str, Any], path: Path) -> dict[str, Any]:
    if report.get("archive_md5") != DOG_PLAY_PANT_ARCHIVE_MD5:
        raise ValueError(f"{path}: report archive MD5 does not match Dog Play Pant source")
    splits = report.get("split_dog_ids")
    if not isinstance(splits, dict) or not all(k in splits for k in ("train", "val", "test")):
        raise ValueError(f"{path}: missing split_dog_ids train/val/test")

    groups = {k: set(str(x) for x in splits[k]) for k in ("train", "val", "test")}
    if any(not v for v in groups.values()):
        raise ValueError(f"{path}: empty dog group split")
    if groups["train"] & groups["val"] or groups["train"] & groups["test"] or groups["val"] & groups["test"]:
        raise ValueError(f"{path}: dog groups overlap across train/val/test")
    if len(groups["test"]) != 1:
        raise ValueError(f"{path}: expected exactly one held-out dog per run")

    test_by_dog = report.get("test_by_dog")
    if not isinstance(test_by_dog, dict) or set(test_by_dog) != groups["test"]:
        raise ValueError(f"{path}: test_by_dog keys do not match held-out test dog IDs")
    test = report.get("test_once")
    if not isinstance(test, dict):
        raise ValueError(f"{path}: missing test_once metrics")
    matrix = test.get("confusion_matrix")
    if (
        not isinstance(matrix, list)
        or len(matrix) != 2
        or any(not isinstance(row, list) or len(row) != 2 for row in matrix)
        or any(not isinstance(x, int) or x < 0 for row in matrix for x in row)
    ):
        raise ValueError(f"{path}: invalid 2x2 confusion matrix")
    if sum(sum(row) for row in matrix) != int(test.get("n", -1)):
        raise ValueError(f"{path}: confusion matrix does not sum to test n")

    # Reports encode negative as row 0 and growl as row 1.
    tn, fp = matrix[0]
    fn, tp = matrix[1]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    balanced_accuracy = (recall + specificity) / 2
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "train_dogs": len(groups["train"]),
        "validation_dogs": len(groups["val"]),
        "test_dogs": len(groups["test"]),
        "test_dog_key": next(iter(groups["test"])),
        "validation_dog_keys": groups["val"],
        "n": int(test["n"]),
        "confusion_matrix": matrix,
        "accuracy": accuracy,
        "specificity": specificity,
        "growl_precision": precision,
        "growl_recall": recall,
        "balanced_accuracy": balanced_accuracy,
        "growl_f1": f1,
        "selected_epoch": report.get("best_epoch"),
    }


def audit_reports(paths: Sequence[Path]) -> dict[str, Any]:
    if len(paths) < 2:
        raise ValueError("At least two held-out-dog reports are required")
    folds = []
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        folds.append(_validate_report(report, path))

    test_keys = [fold["test_dog_key"] for fold in folds]
    if len(set(test_keys)) != len(test_keys):
        raise ValueError("The same dog is used as a held-out test dog in multiple runs")
    val_sets = {tuple(sorted(fold["validation_dog_keys"])) for fold in folds}

    tn = sum(f["confusion_matrix"][0][0] for f in folds)
    fp = sum(f["confusion_matrix"][0][1] for f in folds)
    fn = sum(f["confusion_matrix"][1][0] for f in folds)
    tp = sum(f["confusion_matrix"][1][1] for f in folds)
    total = tn + fp + fn + tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    aggregate = {
        "n": total,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "accuracy": (tn + tp) / total,
        "specificity": specificity,
        "growl_precision": precision,
        "growl_recall": recall,
        "balanced_accuracy": (recall + specificity) / 2,
        "growl_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }

    def mean(key: str) -> float:
        return sum(float(f[key]) for f in folds) / len(folds)

    return {
        "status": "same_source_dog_disjoint_cross_run_audit",
        "source": "Dog Play/Pant Zenodo record 23806945",
        "source_archive_md5": DOG_PLAY_PANT_ARCHIVE_MD5,
        "task": "growl acoustic-event recognition during dog-human social play",
        "fold_count": len(folds),
        "source_dogs": 17,
        "unique_heldout_test_dogs": len(set(test_keys)),
        "validation_dog_grouping_consistent_across_runs": len(val_sets) == 1,
        "per_fold": [
            {
                "fold": i + 1,
                "train_dogs": f["train_dogs"],
                "validation_dogs": f["validation_dogs"],
                "heldout_test_dogs": f["test_dogs"],
                "n": f["n"],
                "confusion_matrix": f["confusion_matrix"],
                "accuracy": f["accuracy"],
                "specificity": f["specificity"],
                "growl_precision": f["growl_precision"],
                "growl_recall": f["growl_recall"],
                "balanced_accuracy": f["balanced_accuracy"],
                "growl_f1": f["growl_f1"],
                "selected_epoch": f["selected_epoch"],
            }
            for i, f in enumerate(folds)
        ],
        "out_of_fold_aggregate": aggregate,
        "equal_weight_mean_across_heldout_dogs": {
            key: mean(key)
            for key in ("accuracy", "specificity", "growl_precision", "growl_recall", "balanced_accuracy", "growl_f1")
        },
        "limitations": [
            "All folds come from the same Dog Play/Pant archive used by the original experiments; this is not external validation.",
            "Only the held-out dog differs between folds; the same validation dog is reused across these reports.",
            "Only the reported three of 17 dogs are represented in test folds.",
            "The task is acoustic growl-event recognition during benign dog-human play, not aggression or threat detection.",
            "Low negative-class specificity means many other dog sounds are misclassified as growls.",
            "No media was re-evaluated; this report is recomputed from archived confusion matrices.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="append", required=True, help="Archived report.json; provide one per fold")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    result = audit_reports([Path(p) for p in args.report])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
