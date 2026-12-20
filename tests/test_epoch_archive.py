import json
import os
import pytest
from ml_pipeline.training.epoch_archive import archive_epoch, inspect, publish


def test_archive_is_immutable_after_latest_replaced(tmp_path):
    run=tmp_path/"test-run"; run.mkdir()
    latest=run/"latest.pt"; latest.write_bytes(b"epoch1")
    config={"source_commit":"a"*40}
    snap=archive_epoch(run,latest,1,config,{"accuracy":.8})
    replacement=run/"new"; replacement.write_bytes(b"epoch2")
    os.replace(replacement,latest)
    assert (snap/"checkpoint.pt").read_bytes()==b"epoch1"
    assert inspect(snap)["epoch"]==1
    assert publish(snap,dry_run=True)["status"]=="verified_dry_run"
    with pytest.raises(ValueError,match="rights"):
        publish(snap)
    with pytest.raises(FileExistsError):
        archive_epoch(run,latest,1,config,{})
    (snap/"checkpoint.pt").write_bytes(b"bad")
    with pytest.raises(ValueError,match="integrity"):
        inspect(snap)


def test_training_writes_each_epoch(tmp_path):
    import torch
    from ml_pipeline.training.portable_video import fit
    torch.set_num_threads(1)
    c=dict(seed=42,epochs=2,patience=2,batch=2,workers=0,device="cpu",
           amp=False,lr=.001,reserve_gib=4,labels=["ordinary_activity","violent_action"],
           frames=4,size=96,unfreeze=0,archive_epochs=True,source_commit="a"*40)
    data=[(torch.tensor([float(i),1.]),i%2,str(i)) for i in range(4)]
    run=tmp_path/"test-run"
    fit(torch.nn.Linear(2,2),data,data,c,run)
    for e in (1,2):
        archive=run/"epochs"/f"epoch-{e:04d}"
        assert inspect(archive)["epoch"]==e
        assert torch.load(archive/"checkpoint.pt",weights_only=True)["epoch"]==e
