"""Multi-resolution dog-box recovery for uploaded-image review.

This is a localisation helper only. It does not infer dog behaviour or threat.
It intentionally uses CPU inference and a deterministic, class-specific NMS pass.
"""
from __future__ import annotations

from math import isfinite
from typing import Any, Sequence


COCO_DOG_CLASS_ID = 16
NMS_IOU_THRESHOLD = 0.55
INFERENCE_PASSES = ((416, 0.45), (640, 0.30))


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = map(float, a[:4])
    bx1, by1, bx2, by2 = map(float, b[:4])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _nms(rows: list[list[float]], threshold: float) -> list[list[float]]:
    pending = sorted(rows, key=lambda row: float(row[4]), reverse=True)
    kept: list[list[float]] = []
    while pending:
        best = pending.pop(0)
        kept.append(best)
        pending = [row for row in pending if _iou(best, row) <= threshold]
    return kept


def detect_dogs_multi_scale(model: Any, images: Sequence[Any]) -> list[list[list[float]]]:
    """Return per-image COCO dog boxes after 416/640 inference and duplicate suppression.

    Each result row is [x1, y1, x2, y2, confidence, class_id]. The supplied
    model must use the standard COCO class mapping where dog is class 16.
    """
    if not images:
        return []

    merged: list[list[list[float]]] = [[] for _ in images]
    for image_size, confidence in INFERENCE_PASSES:
        predictions = list(
            model.predict(
                list(images),
                imgsz=image_size,
                conf=confidence,
                classes=[COCO_DOG_CLASS_ID],
                device="cpu",
                verbose=False,
            )
        )
        if len(predictions) != len(images):
            raise RuntimeError(
                f"Detector returned {len(predictions)} results for {len(images)} images"
            )

        for image_rows, result in zip(merged, predictions, strict=True):
            boxes = getattr(result, "boxes", None)
            data = getattr(boxes, "data", None) if boxes is not None else None
            if data is None:
                continue
            rows = data.tolist() if hasattr(data, "tolist") else list(data)
            for raw in rows:
                if len(raw) < 6:
                    continue
                row = [float(value) for value in raw[:6]]
                if not all(isfinite(value) for value in row):
                    continue
                x1, y1, x2, y2, score, class_id = row
                if int(class_id) != COCO_DOG_CLASS_ID or score <= 0:
                    continue
                if x2 <= x1 or y2 <= y1:
                    continue
                image_rows.append(row)

    return [_nms(rows, NMS_IOU_THRESHOLD) for rows in merged]
