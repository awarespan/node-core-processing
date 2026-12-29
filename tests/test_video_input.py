from types import SimpleNamespace
import sys
import numpy as np
import pytest
from ml_pipeline.inference.video_input import VideoInputProcessor

class FakeCapture:
    def __init__(self, source):
        self.i=0
        self.frames=[np.full((8,8,3),i,dtype=np.uint8) for i in range(12)]
        self.released=False
    def isOpened(self): return True
    def get(self, prop): return {1:6.0,2:12,3:8,4:8}.get(prop,0)
    def read(self):
        if self.i>=len(self.frames): return False,None
        frame=self.frames[self.i]; self.i+=1
        return True,frame
    def release(self): self.released=True

class FakePrediction:
    def __init__(self,n): self.n=n
    def to_dict(self): return {"frame_predictions":self.n}

class FakeRouter:
    def __init__(self):
        self._adapters={}
        self.registry=SimpleNamespace(get_model=lambda _id:None)
        self.visual_calls=[]
    def route_visual(self,frame,allow_shadow=False):
        self.visual_calls.append(int(frame[0,0,0]))
        return [FakePrediction(int(frame[0,0,0]))]
    def route_video(self,frames,allow_shadow=False): return []

def fake_cv2(monkeypatch):
    cap=FakeCapture("sample.mp4")
    monkeypatch.setitem(sys.modules,"cv2",SimpleNamespace(
        VideoCapture=lambda source:cap,CAP_PROP_FPS=1,CAP_PROP_FRAME_COUNT=2,
        CAP_PROP_FRAME_WIDTH=3,CAP_PROP_FRAME_HEIGHT=4))
    return cap

def test_video_file_samples_frames_and_preserves_timestamps(monkeypatch):
    cap=fake_cv2(monkeypatch); router=FakeRouter()
    result=VideoInputProcessor(router,sample_fps=3.0).process("sample.mp4")
    assert result.status=="completed" and result.sampled_frames==6
    assert [f.frame_index for f in result.frames]==[0,2,4,6,8,10]
    assert [f.timestamp_ms for f in result.frames]==pytest.approx(
        [0,333.333,666.667,1000,1333.333,1666.667],abs=0.01)
    assert len(router.visual_calls)==6 and not result.temporal_model_available
    assert "behaviour/threat classification was not performed" in result.notes[0]
    assert cap.released

def test_video_sampling_is_bounded(monkeypatch):
    fake_cv2(monkeypatch); router=FakeRouter()
    result=VideoInputProcessor(router,sample_fps=6,max_sampled_frames=3).process("sample.mp4")
    assert result.sampled_frames==3 and len(router.visual_calls)==3

def test_rejects_invalid_fps(monkeypatch):
    fake_cv2(monkeypatch)
    class BadFPS(FakeCapture):
        def get(self,prop):
            if prop==1:return 0
            return super().get(prop)
    monkeypatch.setitem(sys.modules,"cv2",SimpleNamespace(
        VideoCapture=lambda source:BadFPS(source),CAP_PROP_FPS=1,CAP_PROP_FRAME_COUNT=2,
        CAP_PROP_FRAME_WIDTH=3,CAP_PROP_FRAME_HEIGHT=4))
    with pytest.raises(ValueError,match="FPS"):
        VideoInputProcessor(FakeRouter()).process("bad.mp4")
