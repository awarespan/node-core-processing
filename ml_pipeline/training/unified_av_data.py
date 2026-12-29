"""Canonical provenance-preserving samples for joint AWARESPAN AV training."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class WindowTime:
    start_ms: int
    end_ms: int
    def __post_init__(self):
        if self.start_ms < 0 or self.end_ms <= self.start_ms:
            raise ValueError("invalid media window")
    @property
    def centre_ms(self):
        return (self.start_ms + self.end_ms) / 2.0


@dataclass(frozen=True)
class AVTrainingSample:
    dataset_id: str
    source_id: str
    source_group: str
    split: str
    audio_features: torch.Tensor | None
    video_frames: torch.Tensor | None
    audio_time: WindowTime | None
    video_time: WindowTime | None
    labels: Mapping[str, torch.Tensor | int | float]
    label_masks: Mapping[str, bool]
    event_id: str | None = None

    def __post_init__(self):
        if not self.dataset_id.strip() or not self.source_id.strip() or not self.source_group.strip():
            raise ValueError("dataset_id, source_id and source_group are required")
        if self.split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val or test")
        if (self.audio_features is None) != (self.audio_time is None):
            raise ValueError("audio tensor/time must both exist or both be absent")
        if (self.video_frames is None) != (self.video_time is None):
            raise ValueError("video tensor/time must both exist or both be absent")
        if self.audio_features is None and self.video_frames is None:
            raise ValueError("at least one modality is required")
        if not set(self.label_masks).issubset(self.labels):
            raise ValueError("every label mask requires a label")


def av_pair_is_aligned(sample: AVTrainingSample, tolerance_ms: int = 120) -> bool:
    """Require paired media, same event identity, overlapping windows and close centres."""
    if tolerance_ms < 0:
        raise ValueError("tolerance_ms cannot be negative")
    if sample.audio_features is None or sample.video_frames is None or not sample.event_id:
        return False
    assert sample.audio_time is not None and sample.video_time is not None
    overlap = min(sample.audio_time.end_ms, sample.video_time.end_ms) - max(
        sample.audio_time.start_ms, sample.video_time.start_ms)
    return overlap > 0 and abs(sample.audio_time.centre_ms - sample.video_time.centre_ms) <= tolerance_ms


def validate_group_disjoint(samples: Iterable[AVTrainingSample]) -> dict[str, int]:
    """Reject source/session/subject groups which leak between dataset splits."""
    group_split: dict[str, str] = {}
    counts = {"train": 0, "val": 0, "test": 0}
    for sample in samples:
        prior = group_split.setdefault(sample.source_group, sample.split)
        if prior != sample.split:
            raise ValueError(
                f"source_group {sample.source_group!r} appears in both {prior!r} and {sample.split!r}"
            )
        counts[sample.split] += 1
    return counts


class MultiSourceAVDataset(Dataset):
    """Combine adapters while preserving each source's labels and metadata."""
    def __init__(self, sources: Sequence[Sequence[AVTrainingSample]], split: str):
        if split not in {"train", "val", "test"}:
            raise ValueError("invalid split")
        all_samples = [sample for source in sources for sample in source]
        validate_group_disjoint(all_samples)
        self.samples = [sample for sample in all_samples if sample.split == split]
        self.split = split

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> AVTrainingSample:
        return self.samples[index]


def collate_av_samples(
    samples: Sequence[AVTrainingSample],
    audio_shape: Sequence[int],
    video_shape: Sequence[int],
    fusion_task_names: Iterable[str] = (),
    alignment_tolerance_ms: int = 120,
) -> dict[str, Any]:
    """Batch mixed-modality records; invalidate fusion labels without AV alignment."""
    if not samples:
        raise ValueError("cannot collate an empty batch")
    if len(audio_shape) != 3 or len(video_shape) != 4:
        raise ValueError("audio_shape must be [1,mel,time], video_shape [3,time,height,width]")
    if audio_shape[0] != 1 or video_shape[0] != 3:
        raise ValueError("expected mono log-mel audio and RGB video")
    audio_rows, video_rows = [], []
    audio_present, video_present, av_aligned = [], [], []
    for s in samples:
        if s.audio_features is None:
            audio_rows.append(torch.zeros(tuple(audio_shape), dtype=torch.float32))
        else:
            if tuple(s.audio_features.shape) != tuple(audio_shape):
                raise ValueError(f"audio tensor shape mismatch for source {s.source_id}")
            audio_rows.append(s.audio_features.float())
        if s.video_frames is None:
            video_rows.append(torch.zeros(tuple(video_shape), dtype=torch.float32))
        else:
            if tuple(s.video_frames.shape) != tuple(video_shape):
                raise ValueError(f"video tensor shape mismatch for source {s.source_id}")
            video_rows.append(s.video_frames.float())
        audio_present.append(s.audio_features is not None)
        video_present.append(s.video_frames is not None)
        av_aligned.append(av_pair_is_aligned(s, alignment_tolerance_ms))

    task_names = sorted({name for s in samples for name in s.labels})
    labels: dict[str, torch.Tensor] = {}
    masks: dict[str, torch.Tensor] = {}
    fusion = set(fusion_task_names)
    for name in task_names:
        exemplar = next(torch.as_tensor(s.labels[name]) for s in samples if name in s.labels)
        values = []
        enabled = []
        for s, aligned in zip(samples, av_aligned):
            if name in s.labels:
                value = torch.as_tensor(s.labels[name])
                if value.shape != exemplar.shape:
                    raise ValueError(f"inconsistent label shape for task {name}")
                values.append(value)
            else:
                values.append(torch.zeros_like(exemplar))
            valid = bool(s.label_masks.get(name, False))
            if name in fusion:
                valid = valid and aligned
            enabled.append(valid)
        labels[name] = torch.stack(values)
        masks[name] = torch.tensor(enabled, dtype=torch.bool)

    return {
        "audio_features": torch.stack(audio_rows),
        "video_frames": torch.stack(video_rows),
        "audio_present": torch.tensor(audio_present, dtype=torch.bool),
        "video_present": torch.tensor(video_present, dtype=torch.bool),
        "labels": labels,
        "label_masks": masks,
        "av_aligned": torch.tensor(av_aligned, dtype=torch.bool),
        "dataset_ids": [s.dataset_id for s in samples],
        "source_ids": [s.source_id for s in samples],
        "source_groups": [s.source_group for s in samples],
        "event_ids": [s.event_id for s in samples],
    }
