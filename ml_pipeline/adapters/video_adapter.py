"""Temporal video adapter for AWARESPAN multimodal safety-awareness model.

Handles video frame inference with modality mask integration (video_present, av_aligned).
Integrates with AWARESPANMultiTaskAV.forward() via the existing video_present mask
and av_aligned alignment mask. No siren or actuation changes.
"""

from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml_pipeline.adapters.base import ThreatModelAdapter
from ml_pipeline.schema.predictions import StandardModelPrediction
from ml_pipeline.training.unified_av_data import WindowTime


class TemporalVideoAdapter(nn.Module, ThreatModelAdapter):
    """Video adapter that integrates with AWARESPANMultiTaskAV via modality masks.

    This adapter uses the shared VideoEncoder from the unified AV model,
    making it compatible with the cross-modal attention fusion system.
    """

    def __init__(self, model_id: str = "awarespan-human-video-actions", num_classes: int = 2,
                 hidden_dim: int = 96, **kwargs):
        super().__init__()
        self.model_id = model_id
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.frames_per_clip = 16
        self.sample_fps = 4.0
        self.input_size = (224, 224)
        self.class_map: Dict[int, str] = {}

        # Shared video encoder (same as in AWARESPANMultiTaskAV)
        self.video_encoder = nn.Sequential(
            nn.Conv3d(3, 32, 3, stride=(1, 2, 2), padding=1), nn.GELU(),
            nn.Conv3d(32, 64, 3, stride=(2, 2, 2), padding=1), nn.GELU(),
            nn.Conv3d(64, hidden_dim, 3, padding=1), nn.GELU(),
        )

        # Classification head
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, num_classes)
        )

        self.artifact_path: Optional[str] = None
        self.is_loaded: bool = False
        self.model_version: str = "unknown"

    def load(self, artifact_path: str, config: Optional[Dict[str, Any]] = None) -> bool:
        """Load model weights from artifact path.

        Args:
            artifact_path: Path to model checkpoint file
            config: Optional configuration dict

        Returns:
            True if loading succeeded, False otherwise
        """
        self.artifact_path = artifact_path

        if not artifact_path or not os.path.exists(artifact_path):
            self.is_loaded = False
            self.model_version = "unknown"
            return False

        try:
            # Load checkpoint - handle both torch.save(state) and plain tensor cases
            checkpoint = torch.load(artifact_path, map_location='cpu')

            # If checkpoint is a dict with 'state_dict' or 'model_dict' key
            if isinstance(checkpoint, dict) and ('state_dict' in checkpoint or 'model_dict' in checkpoint):
                state_key = 'state_dict' if 'state_dict' in checkpoint else 'model_dict'
                # Handle module. prefix if DataParallel was used
                state_dict = checkpoint[state_key]
                if list(state_dict.keys())[0].startswith('module.'):
                    state_dict = {k[7:]: v for k, v in state_dict.items()}

                self.video_encoder.load_state_dict(state_dict, strict=False)
                # Try to load head weights if present
                if 'head' in checkpoint or 'classifier' in checkpoint:
                    head_key = 'head' if 'head' in checkpoint else 'classifier'
                    head_state = checkpoint[head_key]
                    if isinstance(head_state, dict) and list(head_state.keys())[0].startswith('module.'):
                        head_state = {k[7:]: v for k, v in head_state.items()}
                    self.head.load_state_dict(head_state, strict=False)
            elif isinstance(checkpoint, dict) and ('epoch' in checkpoint or 'step' in checkpoint):
                # Checkpoint with training metadata, just load encoder
                self.video_encoder.load_state_dict(checkpoint.get('encoder_state_dict', checkpoint), strict=False)
            else:
                # Plain state dict or tensor - load directly
                if isinstance(checkpoint, torch.Tensor):
                    checkpoint = checkpoint.state_dict() if hasattr(checkpoint, 'state_dict') else checkpoint
                if hasattr(checkpoint, 'keys'):
                    self.video_encoder.load_state_dict(checkpoint, strict=False)

            self.is_loaded = True
            self.model_version = os.path.basename(artifact_path).replace('.pt', '').replace('.pth', '')
            return True

        except Exception as e:
            self.is_loaded = False
            self.model_version = "load_failed"
            print(f"Video adapter load error: {e}")
            return False

    def predict(self, video_frames: torch.Tensor, video_present: torch.Tensor,
                av_aligned: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        """Run video inference with modality mask integration.

        Args:
            video_frames: Video frame tensor [B, 3, time, H, W]
            video_present: Boolean tensor [B] - whether video is present for each sample
            av_aligned: Boolean tensor [B] - whether audio-video are aligned (optional)

        Returns:
            Dict with prediction results and modality status
        """
        b = video_frames.shape[0]

        # Modality presence mask
        if video_present is None:
            video_present = torch.ones(b, dtype=torch.bool, device=video_frames.device)
        else:
            video_present = video_present.to(device=video_frames.device, dtype=torch.bool).reshape(-1)

        if video_present.shape[0] != b:
            raise ValueError(f"video_present mask must have one value per sample (got {video_present.shape[0]}, expected {b})")

        if not self.is_loaded:
            # Return uncertain prediction when model not loaded
            return {
                "predictions": torch.zeros(b, self.num_classes, device=video_frames.device),
                "confidence": torch.zeros(b, device=video_frames.device),
                "abstained": torch.ones(b, dtype=torch.bool, device=video_frames.device),
                "modality": "video",
                "is_loaded": False,
                "artifact_path": self.artifact_path,
            }

        # Run video encoder
        if video_frames.ndim != 5 or video_frames.shape[1] != 3:
            raise ValueError(f"video_frames must have shape [B, 3, time, H, W], got {video_frames.shape}")

        h = self.video_encoder(video_frames)

        # Global average pooling over temporal and spatial dimensions
        # Input: [B, hidden_dim, D, H, W] or [B, hidden_dim, T, H, W]
        # After our Conv3d net: output is [B, hidden_dim, seq_reduced, H_reduced, W_reduced]
        # Take mean over all spatial/temporal dims
        if h.dim() == 5:
            h = h.mean(dim=[2, 3, 3])  # avg over D, H, W
        elif h.dim() == 4:
            h = h.mean(dim=[2, 3])  # avg over H, W
        elif h.dim() == 3:
            h = h.mean(dim=1)  # avg over seq

        # Apply head
        logits = self.head(h)  # [B, num_classes]

        # Modulate by video_present mask - zero out predictions when video absent
        logits = logits * video_present[:, None].to(logits.dtype)
        confidence = torch.softmax(logits, dim=-1).max(dim=-1)[0]

        # Determine abstention: if video not present, or if av_aligned=False and this matters
        abstained = torch.zeros(b, dtype=torch.bool, device=video_frames.device)
        if av_aligned is not None:
            if av_aligned.shape[0] != b:
                raise ValueError(f"av_aligned mask must have one value per sample (got {av_aligned.shape[0]}, expected {b})")
            # When av_aligned is False, the 'av' fusion path abstains;
            # for video-only, we just modulate by video_present already above
            abstained = (~av_aligned).bool() & video_present.bool()

        return {
            "predictions": logits,
            "confidence": confidence,
            "abstained": abstained,
            "modality": "video",
            "is_loaded": True,
            "artifact_path": self.artifact_path,
            "model_version": self.model_version,
        }

    def metadata(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "framework": "temporal_video_adapter",
            "modality": "video",
            "task": "temporal_action_recognition",
            "frames_per_clip": self.frames_per_clip,
            "sample_fps": self.sample_fps,
            "input_size": self.input_size,
            "is_loaded": self.is_loaded,
            "num_classes": self.num_classes,
            "hidden_dim": self.hidden_dim,
        }

    def health_check(self) -> bool:
        return self.is_loaded and self.artifact_path is not None
