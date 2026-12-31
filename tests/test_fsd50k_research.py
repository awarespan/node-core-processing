import io
import numpy as np
import soundfile as sf
from ml_pipeline.training.fsd50k_research import extract_clip_embedding

class FakeInterpreter:
    def __init__(self): self.calls=0; self.value=np.zeros((1,521),dtype=np.float32)
    def get_input_details(self): return [{"index":0,"shape":[1,15600]}]
    def get_output_details(self): return [{"index":1,"shape":[1,521]}]
    def set_tensor(self,index,value): assert index==0 and value.shape==(1,15600)
    def invoke(self): self.calls+=1; self.value.fill(float(self.calls))
    def get_tensor(self,index): assert index==1; return self.value

def test_long_fsd50k_clip_is_sampled_in_bounded_windows():
    audio=io.BytesIO()
    sf.write(audio,np.zeros(round(550.25*8000),dtype=np.float32),8000,format="WAV")
    interpreter=FakeInterpreter()
    vector=extract_clip_embedding(audio.getvalue(),interpreter)
    assert vector.shape==(1042,)
    assert np.isfinite(vector).all()
    assert interpreter.calls==24


def test_validation_early_stop_tracks_best_and_stops_after_patience():
    from ml_pipeline.training.fsd50k_research import ValidationEarlyStop
    stopper=ValidationEarlyStop(patience=5)
    values=[0.45,0.50,0.49,0.48,0.47,0.46,0.45]
    stopped_at=None
    for epoch,value in enumerate(values,1):
        improved,stop=stopper.update(value,epoch)
        if stop:
            stopped_at=epoch
            break
    assert stopper.best_epoch==2
    assert stopper.best==0.50
    assert stopped_at==7


def test_fsd50k_noncommercial_licence_is_opt_in_only():
    from ml_pipeline.training.fsd50k_research import license_allowed
    assert license_allowed("http://creativecommons.org/licenses/by/3.0/")
    assert license_allowed("http://creativecommons.org/publicdomain/zero/1.0/")
    nc="http://creativecommons.org/licenses/by-nc/3.0/"
    assert not license_allowed(nc)
    assert license_allowed(nc,allow_noncommercial=True)
    assert not license_allowed("http://creativecommons.org/licenses/sampling+/1.0/",allow_noncommercial=True)
