"""Video-file/live-source ingestion for AWARESPAN inference."""
from __future__ import annotations
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Union
from ml_pipeline.inference.router import InferenceRouter

@dataclass
class VideoFrameResult:
    frame_index: int
    timestamp_ms: float
    visual_predictions: List[Dict[str, Any]] = field(default_factory=list)
    temporal_predictions: List[Dict[str, Any]] = field(default_factory=list)

@dataclass
class VideoInferenceResult:
    source: str
    status: str
    source_fps: float
    source_frame_count: int
    width: int
    height: int
    sampled_fps: float
    sampled_frames: int
    duration_ms: float
    frames: List[VideoFrameResult]
    temporal_model_available: bool
    notes: List[str] = field(default_factory=list)
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

class VideoInputProcessor:
    """Bounded-memory video ingestion with timestamp-preserving sampling."""
    def __init__(self, router: InferenceRouter, sample_fps: float = 4.0,
                 temporal_window_frames: int = 16,
                 max_sampled_frames: Optional[int] = None,
                 allow_shadow: bool = False):
        if sample_fps <= 0: raise ValueError("sample_fps must be positive")
        if temporal_window_frames < 2: raise ValueError("temporal_window_frames must be at least 2")
        if max_sampled_frames is not None and max_sampled_frames < 1:
            raise ValueError("max_sampled_frames must be positive")
        self.router=router; self.sample_fps=float(sample_fps)
        self.temporal_window_frames=int(temporal_window_frames)
        self.max_sampled_frames=max_sampled_frames; self.allow_shadow=allow_shadow

    def process(self, source: Union[str, Path, int]) -> VideoInferenceResult:
        try: import cv2
        except ImportError as exc: raise RuntimeError("OpenCV is required for video input") from exc
        source_arg=str(source) if isinstance(source,Path) else source
        cap=cv2.VideoCapture(source_arg)
        if not cap.isOpened():
            cap.release(); raise ValueError(f"Unable to open video source: {source}")
        frames_out=[]; clip: Deque[Any]=deque(maxlen=self.temporal_window_frames)
        temporal_adapters=[
            a for a in self.router._adapters.values()
            if a.is_loaded and a.metadata().get("modality")=="video"
        ]
        temporal_available=any(
            self.router.registry.get_model(a.model_id) is not None
            and self.router.registry.get_model(a.model_id).state=="deployed"
            for a in temporal_adapters
        )
        try:
            fps=float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            if fps<=0: raise ValueError("Video source has invalid or unavailable FPS metadata")
            stride=max(1,int(round(fps/self.sample_fps)))
            source_index=0; sampled=0
            while True:
                ok,frame=cap.read()
                if not ok: break
                if source_index%stride==0:
                    timestamp_ms=(source_index/fps)*1000.0
                    visual=self.router.route_visual(frame,allow_shadow=self.allow_shadow)
                    clip.append(frame); temporal=[]
                    if len(clip)==self.temporal_window_frames and temporal_available:
                        temporal=self.router.route_video(list(clip),allow_shadow=self.allow_shadow)
                    frames_out.append(VideoFrameResult(
                        frame_index=source_index,timestamp_ms=timestamp_ms,
                        visual_predictions=[p.to_dict() for p in visual],
                        temporal_predictions=[p.to_dict() for p in temporal]))
                    sampled+=1
                    if self.max_sampled_frames is not None and sampled>=self.max_sampled_frames: break
                source_index+=1
        finally: cap.release()
        duration_ms=(count/fps*1000.0) if count>0 else (frames_out[-1].timestamp_ms if frames_out else 0.0)
        notes=[]
        if not temporal_available:
            notes.append("No deployed temporal-video classifier is registered. Per-frame object detection ran, but behaviour/threat classification was not performed.")
        if not frames_out: raise ValueError("Video source contained no decodable sampled frames")
        return VideoInferenceResult(
            source=str(source),status="completed",source_fps=fps,source_frame_count=count,
            width=width,height=height,sampled_fps=fps/stride,sampled_frames=len(frames_out),
            duration_ms=duration_ms,frames=frames_out,temporal_model_available=temporal_available,
            notes=notes)
