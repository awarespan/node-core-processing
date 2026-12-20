import numpy as np
import pytest
from ml_pipeline.training.esc50_research import LABELS, inventory, train, split
from ml_pipeline.training.transfer_manifest import record, verify, safe

def fixture_rows():
    rows=[];blobs={}
    for idx,label in enumerate(LABELS):
        for fold in range(1,6):
            for j in range(8):
                source=str(10000*idx+100*fold+j)
                name=f"{fold}-{source}-A-{idx}.wav"
                rows.append(dict(category=label,filename=name,fold=str(fold),src_file=source,esc10="False"))
                blobs["audio/"+name]={"size":441044,"sha":"a"*40}
    return rows,blobs

def test_inventory():
    rows,blobs=fixture_rows()
    data=inventory(rows,blobs)
    assert len(data)==320
    assert sum(r["split"]=="train" for r in data)==192
    assert sum(r["split"]=="test" for r in data)==64
    rows[8]["src_file"]=rows[0]["src_file"]
    with pytest.raises(ValueError,match="leakage"): inventory(rows,blobs)

def test_classifier_frozen_features():
    rows,blobs=fixture_rows()
    data=inventory(rows,blobs)
    x=np.eye(len(LABELS))[[LABELS.index(r["category"]) for r in data]]
    metrics,weights=train(x,data)
    assert metrics["validation"]["accuracy"]==1
    assert metrics["held_out_fold5"]["accuracy"]==1
    assert weights["weights"].shape==(len(LABELS),len(LABELS))

def test_transfer_integrity(tmp_path):
    (tmp_path/"data.bin").write_bytes(b"hello")
    item=record(tmp_path, "data.bin")
    m={"files":[item],"count":1,"bytes":5}
    assert verify(tmp_path,m)["status"]=="verified"
    (tmp_path/"data.bin").write_bytes(b"wrong")
    with pytest.raises(ValueError,match="mismatch"): verify(tmp_path,m)
    with pytest.raises(ValueError): safe(tmp_path,"../outside")
