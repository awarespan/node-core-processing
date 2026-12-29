import pytest
import torch
from ml_pipeline.training.unified_av_data import (
    AVTrainingSample, WindowTime, av_pair_is_aligned,
    collate_av_samples, validate_group_disjoint, MultiSourceAVDataset,
)


def sample(source, group, split="train", audio=True, video=True,
           a_time=(0, 1000), v_time=(0, 1000), event="event-1"):
    return AVTrainingSample(
        dataset_id="fixture", source_id=source, source_group=group, split=split,
        audio_features=torch.ones(1, 16, 20) if audio else None,
        video_frames=torch.ones(3, 4, 16, 16) if video else None,
        audio_time=WindowTime(*a_time) if audio else None,
        video_time=WindowTime(*v_time) if video else None,
        labels={"audio_task": 1, "video_task": 0, "fusion_task": 1},
        label_masks={"audio_task": True, "video_task": True, "fusion_task": True},
        event_id=event,
    )


def test_av_alignment_requires_both_media_overlap_and_event_identity():
    aligned = sample("cam1", "session1")
    assert av_pair_is_aligned(aligned)
    assert not av_pair_is_aligned(sample("cam2", "session2", audio=False))
    assert not av_pair_is_aligned(sample("cam3", "session3", event=None))
    shifted = sample("cam4", "session4", a_time=(300, 1300), v_time=(0, 1000))
    assert not av_pair_is_aligned(shifted, tolerance_ms=120)


def test_collator_masks_fusion_labels_for_unaligned_and_missing_video():
    good = sample("cam1", "s1")
    shifted = sample("cam2", "s2", a_time=(300, 1300), v_time=(0, 1000))
    audio_only = sample("mic1", "s3", video=False)
    batch = collate_av_samples(
        [good, shifted, audio_only],
        audio_shape=(1, 16, 20), video_shape=(3, 4, 16, 16),
        fusion_task_names={"fusion_task"},
    )
    assert batch["audio_features"].shape == (3, 1, 16, 20)
    assert batch["video_frames"].shape == (3, 3, 4, 16, 16)
    assert batch["audio_present"].tolist() == [True, True, True]
    assert batch["video_present"].tolist() == [True, True, False]
    assert batch["label_masks"]["fusion_task"].tolist() == [True, False, False]
    assert batch["label_masks"]["audio_task"].tolist() == [True, True, True]


def test_group_leakage_across_splits_is_rejected():
    train = sample("cam1", "same-session", split="train", video=False)
    val = sample("cam2", "same-session", split="val", video=False)
    with pytest.raises(ValueError, match="appears in both"):
        validate_group_disjoint([train, val])
    with pytest.raises(ValueError, match="appears in both"):
        MultiSourceAVDataset([[train], [val]], split="train")


def test_invalid_timestamp_or_empty_sample_is_rejected():
    with pytest.raises(ValueError, match="invalid media window"):
        WindowTime(50, 50)
    with pytest.raises(ValueError, match="at least one modality"):
        AVTrainingSample(
            dataset_id="x", source_id="x", source_group="x", split="train",
            audio_features=None, video_frames=None, audio_time=None, video_time=None,
            labels={}, label_masks={},
        )
