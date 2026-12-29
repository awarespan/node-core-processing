"""Shared multi-task audiovisual model used by the AWARESPAN joint trainer.

Inputs are log-mel tensors [B,1,n_mels,T] and RGB clips [B,3,T,H,W].
Missing modalities are represented by zero tensors plus explicit presence masks.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class TaskSpec:
    name: str
    num_classes: int
    modality: str  # audio, video, or av
    loss: str = "cross_entropy"  # cross_entropy or binary_cross_entropy
    weight: float = 1.0
    class_weights: tuple[float, ...] | None = None

    def __post_init__(self):
        if not self.name.isidentifier():
            raise ValueError("task names must be valid identifiers")
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least two")
        if self.modality not in {"audio", "video", "av"}:
            raise ValueError("modality must be audio, video, or av")
        if self.loss not in {"cross_entropy", "binary_cross_entropy"}:
            raise ValueError("unsupported task loss")
        if self.weight <= 0:
            raise ValueError("task weight must be positive")
        if self.class_weights is not None:
            if self.loss != "cross_entropy" or len(self.class_weights) != self.num_classes:
                raise ValueError("class_weights require cross_entropy and one weight per class")
            if any(value <= 0 or not torch.isfinite(torch.tensor(value)) for value in self.class_weights):
                raise ValueError("class_weights must be finite and positive")


class AudioEncoder(nn.Module):
    """Compact temporal CNN over log-mel spectrogram windows."""
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=(2, 1), padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=(2, 2), padding=1), nn.GELU(),
            nn.Conv2d(64, dim, 3, stride=(2, 1), padding=1), nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError("audio_features must have shape [B,1,n_mels,time]")
        h = self.net(x)
        return h.mean(dim=2).transpose(1, 2)


class VideoEncoder(nn.Module):
    """Shared spatiotemporal CNN; retains a sequence of temporal tokens."""
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(3, 32, 3, stride=(1, 2, 2), padding=1), nn.GELU(),
            nn.Conv3d(32, 64, 3, stride=(2, 2, 2), padding=1), nn.GELU(),
            nn.Conv3d(64, dim, 3, padding=1), nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5 or x.shape[1] != 3:
            raise ValueError("video_frames must have shape [B,3,time,height,width]")
        h = self.net(x)
        return h.mean(dim=(-1, -2)).transpose(1, 2)



def masked_multitask_loss(outputs: dict[str, torch.Tensor], batch: dict[str, Any],
                          tasks: Iterable[TaskSpec]) -> tuple[torch.Tensor | None, dict[str, dict[str, float]]]:
    """Compute only losses supported by each sample's labels and available modalities."""
    device = next(iter(outputs.values())).device
    audio_present = batch["audio_present"].to(device=device, dtype=torch.bool)
    video_present = batch["video_present"].to(device=device, dtype=torch.bool)
    total = None
    weight_sum = 0.0
    metrics: dict[str, dict[str, float]] = {}
    for spec in tasks:
        if spec.name not in batch.get("labels", {}) or spec.name not in batch.get("label_masks", {}):
            continue
        mask = batch["label_masks"][spec.name].to(device=device, dtype=torch.bool).reshape(-1)
        if spec.modality in {"audio", "av"}:
            mask = mask & audio_present
        if spec.modality in {"video", "av"}:
            mask = mask & video_present
        if spec.modality == "av":
            aligned = batch.get("av_aligned")
            mask = (torch.zeros_like(mask) if aligned is None else
                    mask & aligned.to(device=device, dtype=torch.bool).reshape(-1))
        count = int(mask.sum().item())
        if not count:
            continue
        logits = outputs[spec.name][mask]
        labels = batch["labels"][spec.name].to(device=device)[mask]
        if spec.loss == "cross_entropy":
            class_weights = (torch.tensor(spec.class_weights, device=device, dtype=logits.dtype)
                             if spec.class_weights is not None else None)
            loss = F.cross_entropy(logits, labels.long(), weight=class_weights)
        else:
            loss = F.binary_cross_entropy_with_logits(logits, labels.float())
        total = loss * spec.weight if total is None else total + loss * spec.weight
        weight_sum += spec.weight
        metrics[spec.name] = {"loss": float(loss.detach().item()), "samples": float(count)}
    return (total / weight_sum if total is not None else None), metrics


def run_epoch(model: AWARESPANMultiTaskAV, loader, device: torch.device | str,
              optimizer: torch.optim.Optimizer | None = None) -> dict[str, Any]:
    """Run one joint epoch. A None optimizer selects evaluation mode."""
    training = optimizer is not None
    model.train(training)
    aggregate: dict[str, dict[str, float]] = {}
    total_loss = 0.0
    steps = 0
    for batch in loader:
        audio = batch["audio_features"].to(device)
        video = batch["video_frames"].to(device)
        ap = batch["audio_present"].to(device)
        vp = batch["video_present"].to(device)
        outputs = model(audio, video, ap, vp, batch.get("av_aligned"))
        loss, task_stats = masked_multitask_loss(outputs, batch, model.tasks)
        if loss is None:
            continue
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        total_loss += float(loss.detach().item())
        steps += 1
        for name, stats in task_stats.items():
            row = aggregate.setdefault(name, {"weighted_loss_sum": 0.0, "samples": 0.0})
            row["weighted_loss_sum"] += stats["loss"] * stats["samples"]
            row["samples"] += stats["samples"]
    return {
        "loss": total_loss / max(steps, 1), "steps_with_supervision": steps,
        "tasks": {k: {"mean_loss": v["weighted_loss_sum"] / max(v["samples"], 1.0),
                      "samples": int(v["samples"])} for k, v in aggregate.items()},
        "mode": "train" if training else "eval",
    }


def save_checkpoint(model: AWARESPANMultiTaskAV, path: str | Path, metadata: dict[str, Any]) -> None:
    """Save a self-describing shared checkpoint; callers must choose a new path."""
    dest = Path(path)
    if dest.exists():
        raise FileExistsError(f"refusing to overwrite checkpoint: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "schema_version": 1,
        "architecture": "awarespan_multitask_av_v1",
        "tasks": [asdict(t) for t in model.tasks],
        "model_state_dict": model.state_dict(),
        "metadata": metadata,
    }, dest)
class AWARESPANMultiTaskAV(nn.Module):
    """One checkpoint: shared audio/video encoders, cross-attention and task heads."""
    def __init__(self, tasks: Iterable[TaskSpec], hidden_dim: int = 96,
                 attention_heads: int = 4):
        super().__init__()
        self.tasks = tuple(tasks)
        if not self.tasks or len({t.name for t in self.tasks}) != len(self.tasks):
            raise ValueError("provide uniquely named task specifications")
        if hidden_dim % attention_heads:
            raise ValueError("hidden_dim must be divisible by attention_heads")
        self.audio_encoder = AudioEncoder(hidden_dim)
        self.video_encoder = VideoEncoder(hidden_dim)
        self.audio_to_video = nn.MultiheadAttention(hidden_dim, attention_heads, batch_first=True)
        self.video_to_audio = nn.MultiheadAttention(hidden_dim, attention_heads, batch_first=True)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2), nn.GELU(),
            nn.Dropout(0.1), nn.Linear(hidden_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim),
        )
        self.heads = nn.ModuleDict({
            t.name: nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, t.num_classes))
            for t in self.tasks
        })

    @staticmethod
    def _presence(mask: torch.Tensor | None, batch: int, device: torch.device) -> torch.Tensor:
        if mask is None:
            return torch.ones(batch, dtype=torch.bool, device=device)
        mask = mask.to(device=device, dtype=torch.bool).reshape(-1)
        if mask.numel() != batch:
            raise ValueError("modality presence mask must have one value per sample")
        return mask

    def forward(self, audio_features: torch.Tensor, video_frames: torch.Tensor,
                audio_present: torch.Tensor | None = None,
                video_present: torch.Tensor | None = None,
                av_aligned: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if audio_features.shape[0] != video_frames.shape[0]:
            raise ValueError("audio and video batches must have equal batch size")
        b = audio_features.shape[0]
        ap = self._presence(audio_present, b, audio_features.device)
        vp = self._presence(video_present, b, video_frames.device)
        aligned = (torch.zeros(b, dtype=torch.bool, device=audio_features.device)
                   if av_aligned is None else self._presence(av_aligned, b, audio_features.device))
        required = {task.modality for task in self.tasks}
        reps: dict[str, torch.Tensor] = {}

        # Skip branches which no task in this run consumes.
        if "audio" in required or "av" in required:
            a = self.audio_encoder(audio_features)
            a = a * ap[:, None, None].to(a.dtype)
            reps["audio"] = a.mean(1)

        if "video" in required or "av" in required:
            v = self.video_encoder(video_frames)
            v = v * vp[:, None, None].to(v.dtype)
            reps["video"] = v.mean(1)

        if "av" in required:
            # Cross-modal features are valid only when both modalities are present.
            a_to_v, _ = self.audio_to_video(a, v, v, need_weights=False)
            v_to_a, _ = self.video_to_audio(v, a, a, need_weights=False)
            paired = ap & vp & aligned
            paired_tokens = paired.to(a.dtype)[:, None, None]
            a_to_v = a_to_v * paired_tokens
            v_to_a = v_to_a * paired_tokens
            fused = self.fusion(torch.cat(
                (reps["audio"], reps["video"], a_to_v.mean(1), v_to_a.mean(1)), dim=-1
            ))
            reps["av"] = fused * paired.to(fused.dtype)[:, None]

        return {task.name: self.heads[task.name](reps[task.modality]) for task in self.tasks}
