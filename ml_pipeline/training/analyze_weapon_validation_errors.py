"""Validation-only per-image weapon detector error analysis.

This tool intentionally accepts only the registered validation image directory.
It never reads train or test labels/media and never modifies checkpoint files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_validation(data_yaml: Path) -> tuple[list[Path], Path, Path]:
    config = yaml.safe_load(data_yaml.read_text())
    root = Path(config.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    val_value = Path(config["val"])
    if val_value.is_absolute():
        image_dir = val_value
    else:
        image_dir = root / val_value
    image_dir = image_dir.resolve()

    # Hard gate: validation-only directory; do not allow train/test paths.
    if image_dir.name != "validation" or image_dir.parent.name != "images":
        raise RuntimeError(f"Refusing non-validation path: {image_dir}")
    if any(part.lower() in {"test", "testing"} for part in image_dir.parts):
        raise RuntimeError(f"Refusing test path: {image_dir}")

    labels_dir = root / "labels" / "validation"
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in {
        ".jpg", ".jpeg", ".png", ".webp", ".bmp"
    })
    if not images:
        raise RuntimeError(f"No validation images at {image_dir}")
    missing = [p.name for p in images if not (labels_dir / f"{p.stem}.txt").is_file()]
    if missing:
        raise RuntimeError(f"Missing validation labels for {len(missing)} images: {missing[:5]}")
    return images, labels_dir, image_dir


def load_boxes(path: Path, width: int, height: int) -> np.ndarray:
    rows = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) < 5:
            continue
        cls = int(float(fields[0]))
        x, y, w, h = map(float, fields[1:5])
        rows.append([cls, (x - w / 2) * width, (y - h / 2) * height,
                     (x + w / 2) * width, (y + h / 2) * height])
    return np.asarray(rows, dtype=np.float32).reshape((-1, 5))


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    left = np.maximum(a[:, None, :2], b[None, :, :2])
    right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.maximum(0.0, right - left)
    intersection = wh[..., 0] * wh[..., 1]
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - intersection
    return intersection / np.maximum(union, 1e-9)


def size_band(box: np.ndarray, width: int, height: int) -> str:
    area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    fraction = area / max(1.0, width * height)
    if fraction < 0.01:
        return "small_lt_1pct"
    if fraction < 0.05:
        return "medium_1_to_5pct"
    return "large_ge_5pct"


def evaluate_model(
    model_path: Path,
    model_id: str,
    images: list[Path],
    labels_dir: Path,
    thresholds: list[float],
    output_dir: Path,
    image_size: int,
    batch: int,
) -> dict:
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    model_hash = sha256(model_path)
    model = YOLO(str(model_path))
    predictions = {}
    stream = model.predict(
        source=[str(path) for path in images],
        imgsz=image_size,
        conf=0.001,
        iou=0.7,
        max_det=300,
        device="cpu",
        batch=batch,
        workers=2,
        stream=True,
        verbose=False,
        save=False,
    )
    for result in stream:
        name = Path(result.path).name
        width, height = result.orig_shape[1], result.orig_shape[0]
        gt = load_boxes(labels_dir / f"{Path(name).stem}.txt", width, height)
        if result.boxes is None or len(result.boxes) == 0:
            pred = np.zeros((0, 6), dtype=np.float32)
        else:
            pred = result.boxes.data.detach().cpu().numpy().astype(np.float32)
        predictions[name] = {"gt": gt, "pred": pred, "width": width, "height": height}

    if len(predictions) != len(images):
        raise RuntimeError(f"{model_id}: predicted {len(predictions)} of {len(images)} validation images")

    summaries = {}
    for threshold in thresholds:
        tp_total = fp_total = fn_total = 0
        misses = []
        false_positives = []
        per_image = []
        size_counts = defaultdict(lambda: {"gt": 0, "tp": 0, "fn": 0})

        for name, record in predictions.items():
            gt_all = record["gt"]
            gt_mask = gt_all[:, 0] == 0 if len(gt_all) else np.zeros(0, dtype=bool)
            gt = gt_all[gt_mask, 1:5] if len(gt_all) else np.zeros((0, 4), dtype=np.float32)
            pred_all = record["pred"]
            # Keep every raw proposal for diagnostic overlap/confidence on misses;
            # apply the selected confidence threshold only for the scored matching.
            all_class_predictions = (
                pred_all[pred_all[:, 5] == 0, :5]
                if len(pred_all) else np.zeros((0, 5), dtype=np.float32)
            )
            pred = all_class_predictions[
                all_class_predictions[:, 4] >= threshold
            ] if len(all_class_predictions) else np.zeros((0, 5), dtype=np.float32)
            order = np.argsort(-pred[:, 4]) if len(pred) else []
            overlaps = iou_matrix(pred[:, :4], gt)
            diagnostic_overlaps = iou_matrix(all_class_predictions[:, :4], gt)
            matched_gt: set[int] = set()
            tp = fp = 0

            for pred_index in order:
                row = overlaps[pred_index]
                best_gt = int(np.argmax(row)) if len(row) else -1
                best_iou = float(row[best_gt]) if best_gt >= 0 else 0.0
                if best_gt >= 0 and best_iou >= 0.50 and best_gt not in matched_gt:
                    matched_gt.add(best_gt)
                    tp += 1
                    box = gt[best_gt]
                    band = size_band(box, record["width"], record["height"])
                    size_counts[band]["tp"] += 1
                else:
                    fp += 1
                    false_positives.append({
                        "model": model_id, "threshold": threshold, "image": name,
                        "confidence": float(pred[pred_index, 4]), "best_iou": best_iou,
                    })

            fn_indices = [idx for idx in range(len(gt)) if idx not in matched_gt]
            for gt_index in fn_indices:
                box = gt[gt_index]
                best_iou = float(diagnostic_overlaps[:, gt_index].max()) if len(all_class_predictions) else 0.0
                best_conf = (
                    float(all_class_predictions[diagnostic_overlaps[:, gt_index].argmax(), 4])
                    if len(all_class_predictions) else 0.0
                )
                band = size_band(box, record["width"], record["height"])
                size_counts[band]["fn"] += 1
                misses.append({
                    "model": model_id, "threshold": threshold, "image": name,
                    "bbox_xyxy": [round(float(x), 2) for x in box],
                    "bbox_area_fraction": round(
                        float(max(0, box[2]-box[0]) * max(0, box[3]-box[1]) /
                              max(1, record["width"]*record["height"])), 6
                    ),
                    "size_band": band,
                    "best_prediction_iou": round(best_iou, 4),
                    "best_prediction_confidence": round(best_conf, 4),
                })
            for gt_index, box in enumerate(gt):
                band = size_band(box, record["width"], record["height"])
                size_counts[band]["gt"] += 1

            fn = len(fn_indices)
            tp_total += tp
            fp_total += fp
            fn_total += fn
            per_image.append({
                "model": model_id, "threshold": threshold, "image": name,
                "ground_truth": len(gt), "predictions": len(pred), "tp": tp, "fp": fp, "fn": fn,
            })

        precision = tp_total / max(1, tp_total + fp_total)
        recall = tp_total / max(1, tp_total + fn_total)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        summaries[str(threshold)] = {
            "images": len(images), "ground_truth_boxes": tp_total + fn_total,
            "true_positive": tp_total, "false_positive": fp_total, "false_negative": fn_total,
            "precision_iou50": precision, "recall_iou50": recall, "f1_iou50": f1,
            "misses_by_size": dict(size_counts),
            "top_missed_images": sorted(
                [
                    {"image": row["image"], "fn_count": sum(
                        1 for miss in misses if miss["image"] == row["image"]
                    )}
                    for row in per_image
                ],
                key=lambda item: item["fn_count"], reverse=True
            )[:25],
        }

        stem = f"{model_id}_conf_{str(threshold).replace('.', 'p')}"
        for filename, rows in ((f"{stem}_misses.csv", misses), (f"{stem}_false_positives.csv", false_positives),
                               (f"{stem}_per_image.csv", per_image)):
            path = output_dir / filename
            fieldnames = sorted({key for row in rows for key in row}) if rows else ["model", "threshold"]
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

    return {"model_id": model_id, "model_path": str(model_path), "model_sha256": model_hash,
            "image_size": image_size, "iou_match_threshold": 0.50, "results": summaries}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    images, labels, image_dir = load_validation(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "VALIDATION_ONLY.txt").write_text(
        "Only images/validation and labels/validation were opened. Train and test partitions were not read.\n",
        encoding="utf-8",
    )
    thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "validation_only_not_final_test",
        "validation_image_dir": str(image_dir),
        "validation_image_count": len(images),
        "validation_label_count": len(images),
        "train_or_test_accessed": False,
        "data_yaml_sha256": sha256(args.data),
        "thresholds": thresholds,
        "models": [
            evaluate_model(args.parent, "parent_refine2b", images, labels, thresholds, args.output, args.imgsz, args.batch),
            evaluate_model(args.candidate, "candidate_occlusion_r3", images, labels, thresholds, args.output, args.imgsz, args.batch),
        ],
    }
    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report_digest = sha256(report_path)
    report_path.with_name("report.json.sha256").write_text(
        f"{report_digest}  report.json\n", encoding="utf-8"
    )
    print(json.dumps({
        model["model_id"]: {
            threshold: {
                "P": round(metrics["precision_iou50"], 4),
                "R": round(metrics["recall_iou50"], 4),
                "F1": round(metrics["f1_iou50"], 4),
                "TP": metrics["true_positive"],
                "FP": metrics["false_positive"],
                "FN": metrics["false_negative"],
                "misses_by_size": metrics["misses_by_size"],
            }
            for threshold, metrics in model["results"].items()
        } for model in report["models"]
    }, indent=2))
    print(f"REPORT {report_path}")
    print(f"SHA256 {report_digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
