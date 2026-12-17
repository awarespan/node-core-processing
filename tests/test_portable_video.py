import json
import pytest
import torch
from ml_pipeline.training.portable_video import fit, model_for, safe_output

def config():
    return dict(seed=42, epochs=2, patience=2, batch=2, workers=0, device="cpu",
                amp=False, lr=.001, reserve_gib=4, labels=["ordinary_activity","violent_action"],
                frames=4, size=96, unfreeze=0)

def toy():
    torch.manual_seed(42)
    return torch.nn.Linear(2,2)

def dataset():
    return [(torch.tensor([float(i), 1.0]), i%2, str(i)) for i in range(4)]

def test_resume_matches_complete(tmp_path):
    torch.set_num_threads(1)
    c=config()
    d=dataset()
    full=fit(toy(),d,d,c,tmp_path/"full")
    pause=fit(toy(),d,d,c,tmp_path/"pause",stop_after=1)
    assert pause["status"]=="paused"
    resumed=fit(toy(),d,d,c,tmp_path/"pause",resume=True)
    assert full["history"]==resumed["history"]
    a=torch.load(tmp_path/"full"/"candidate.pt",weights_only=True)
    b=torch.load(tmp_path/"pause"/"candidate.pt",weights_only=True)
    for key in a["state_dict"]:
        assert torch.equal(a["state_dict"][key], b["state_dict"][key])
    with pytest.raises(ValueError,match="provenance mismatch"):
        fit(toy(),d,d,dict(c,seed=99),tmp_path/"pause",resume=True)

def test_model_forward_and_frozen_encoder():
    torch.set_num_threads(1)
    m=model_for(config())
    m.train()
    prediction=m(torch.zeros(2,4,3,96,96))
    assert prediction.shape==(2,2)
    prediction.sum().backward()
    assert all(p.grad is None for p in m.encoder.parameters())
    assert m.head.weight.grad is not None
    assert not m.encoder.training

def test_production_output_rejected(tmp_path):
    with pytest.raises(ValueError):
        safe_output(tmp_path/"models"/"deployed"/"run")
