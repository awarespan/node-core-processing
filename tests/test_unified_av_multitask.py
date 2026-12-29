import torch
import pytest
from ml_pipeline.training.unified_av_multitask import (
    AWARESPANMultiTaskAV, TaskSpec, masked_multitask_loss, run_epoch, save_checkpoint,
)


def make_batch():
    return {
        "audio_features": torch.randn(2, 1, 32, 24),
        "video_frames": torch.randn(2, 3, 4, 32, 32),
        "audio_present": torch.tensor([True, True]),
        "video_present": torch.tensor([True, False]),
        "av_aligned": torch.tensor([True, False]),
        "labels": {
            "sound_event": torch.tensor([0, 1]),
            "person_action": torch.tensor([1, 0]),
            "event_context": torch.tensor([2, 1]),
        },
        "label_masks": {
            "sound_event": torch.tensor([True, True]),
            "person_action": torch.tensor([True, True]),
            "event_context": torch.tensor([True, True]),
        },
    }


def make_model():
    return AWARESPANMultiTaskAV([
        TaskSpec("sound_event", 4, "audio"),
        TaskSpec("person_action", 2, "video"),
        TaskSpec("event_context", 3, "av"),
    ], hidden_dim=24, attention_heads=2)


def test_shared_model_routes_three_task_modalities():
    model = make_model()
    batch = make_batch()
    output = model(batch["audio_features"], batch["video_frames"],
                   batch["audio_present"], batch["video_present"], batch["av_aligned"])
    assert output["sound_event"].shape == (2, 4)
    assert output["person_action"].shape == (2, 2)
    assert output["event_context"].shape == (2, 3)


def test_loss_masks_missing_modality_and_unlabelled_examples():
    model = make_model()
    batch = make_batch()
    output = model(batch["audio_features"], batch["video_frames"],
                   batch["audio_present"], batch["video_present"], batch["av_aligned"])
    loss, stats = masked_multitask_loss(output, batch, model.tasks)
    assert loss is not None and torch.isfinite(loss)
    assert stats["sound_event"]["samples"] == 2
    assert stats["person_action"]["samples"] == 1
    assert stats["event_context"]["samples"] == 1
    batch["audio_present"].zero_()
    batch["video_present"].zero_()
    loss, stats = masked_multitask_loss(output, batch, model.tasks)
    assert loss is None
    assert stats == {}


def test_joint_epoch_updates_both_shared_encoders_and_checkpoint_is_safe(tmp_path):
    torch.manual_seed(7)
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    stats = run_epoch(model, [make_batch()], "cpu", optimizer)
    assert stats["steps_with_supervision"] == 1
    assert {"sound_event", "person_action", "event_context"} <= set(stats["tasks"])
    assert model.audio_encoder.net[0].weight.grad is not None
    assert model.video_encoder.net[0].weight.grad is not None
    target = tmp_path / "shared.pt"
    save_checkpoint(model, target, {"purpose": "unit-test"})
    assert target.is_file()
    try:
        save_checkpoint(model, target, {})
    except FileExistsError:
        pass
    else:
        raise AssertionError("checkpoint writer must not overwrite")


def test_av_supervision_requires_alignment_and_audio_only_skips_video():
    audio_model = AWARESPANMultiTaskAV([TaskSpec("audio_only", 3, "audio")],
                                       hidden_dim=24, attention_heads=2)
    class ForbiddenVideo(torch.nn.Module):
        def forward(self, _):
            raise AssertionError("audio-only task must skip video encoder")
    audio_model.video_encoder = ForbiddenVideo()
    out = audio_model(torch.randn(2, 1, 32, 24), torch.randn(2, 3, 4, 32, 32),
                      torch.tensor([True, True]), torch.tensor([False, False]))
    assert out["audio_only"].shape == (2, 3)

    model = make_model()
    batch = make_batch()
    batch["av_aligned"] = torch.tensor([False, False])
    out = model(batch["audio_features"], batch["video_frames"], batch["audio_present"],
                batch["video_present"], batch["av_aligned"])
    loss, stats = masked_multitask_loss(out, batch, model.tasks)
    assert loss is not None and "event_context" not in stats
    batch.pop("av_aligned")
    loss, stats = masked_multitask_loss(out, batch, model.tasks)
    assert loss is not None and "event_context" not in stats


def test_class_weighted_cross_entropy_is_supported_and_validated():
    with pytest.raises(ValueError):
        TaskSpec("bad_weights", 3, "audio", class_weights=(1.0, 0.0, 1.0))
    task = TaskSpec("weighted_audio", 2, "audio", class_weights=(0.5, 2.0))
    model = AWARESPANMultiTaskAV([task], hidden_dim=24, attention_heads=2)
    batch = {
        "audio_features": torch.randn(2, 1, 32, 24),
        "video_frames": torch.randn(2, 3, 4, 32, 32),
        "audio_present": torch.tensor([True, True]),
        "video_present": torch.tensor([False, False]),
        "labels": {"weighted_audio": torch.tensor([0, 1])},
        "label_masks": {"weighted_audio": torch.tensor([True, True])},
    }
    output = model(batch["audio_features"], batch["video_frames"],
                   batch["audio_present"], batch["video_present"])
    loss, stats = masked_multitask_loss(output, batch, model.tasks)
    assert loss is not None and torch.isfinite(loss)
    assert stats["weighted_audio"]["samples"] == 2
