"""Research-only rolling evidence buffer; never classifies or triggers actions."""
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

@dataclass(frozen=True)
class TrackObservation:
    timestamp_ms: int
    frame_id: int
    track_id: int
    subject_type: str
    bbox_xyxy: Tuple[float, float, float, float]
    detection_confidence: float
    model_id: str = ""

    def __post_init__(self):
        if min(self.timestamp_ms, self.frame_id, self.track_id) < 0:
            raise ValueError('timestamps and IDs must be non-negative')
        if self.subject_type not in {'person', 'dog'}:
            raise ValueError('only person and dog tracks are in scope')
        if len(self.bbox_xyxy) != 4:
            raise ValueError('bbox must be x1,y1,x2,y2')
        x1,y1,x2,y2 = self.bbox_xyxy
        if x2 <= x1 or y2 <= y1:
            raise ValueError('bbox must have positive area')
        if not 0 <= self.detection_confidence <= 1:
            raise ValueError('confidence must be within [0,1]')

@dataclass(frozen=True)
class EvidenceWindow:
    track_id: int
    subject_type: str
    start_ms: int
    end_ms: int
    observations: Tuple[TrackObservation, ...]
    @property
    def duration_ms(self): return self.end_ms - self.start_ms

class TemporalEvidenceBuffer:
    """Bounded per-track observations, not a behaviour verdict."""
    def __init__(self, window_ms=5000, max_observations=64,
                 min_observations=3, min_duration_ms=500):
        if window_ms <= 0 or max_observations <= 0 or min_observations < 1:
            raise ValueError('buffer limits must be positive')
        if min_observations > max_observations or min_duration_ms < 0:
            raise ValueError('invalid minimum evidence requirements')
        self.window_ms=window_ms; self.max_observations=max_observations
        self.min_observations=min_observations; self.min_duration_ms=min_duration_ms
        self._tracks: Dict[int, Deque[TrackObservation]] = {}
    def add(self, obs: TrackObservation):
        q=self._tracks.setdefault(obs.track_id,deque())
        if q and obs.timestamp_ms < q[-1].timestamp_ms:
            raise ValueError('per-track timestamps must be ordered')
        if q and obs.frame_id == q[-1].frame_id:
            raise ValueError('duplicate frame observation')
        if q and obs.subject_type != q[-1].subject_type:
            raise ValueError('track subject type cannot change')
        q.append(obs); cutoff=obs.timestamp_ms-self.window_ms
        while q and q[0].timestamp_ms < cutoff: q.popleft()
        while len(q) > self.max_observations: q.popleft()
    def window_for(self, track_id: int) -> Optional[EvidenceWindow]:
        q=self._tracks.get(track_id)
        if not q or len(q) < self.min_observations: return None
        items=tuple(q); start=items[0].timestamp_ms; end=items[-1].timestamp_ms
        if end-start < self.min_duration_ms: return None
        return EvidenceWindow(track_id,items[-1].subject_type,start,end,items)
    def active_track_ids(self): return tuple(sorted(self._tracks))
    def clear(self, track_id=None):
        if track_id is None: self._tracks.clear()
        else: self._tracks.pop(track_id,None)
