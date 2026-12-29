import numpy as np
import torch
from ml_pipeline.training.prs_skeleton_tcn import sequence_features,MotionTCN

def test_prs_tcn_sequence_shape_and_forward(tmp_path):
    t=18;s=np.zeros((2,t,17,3),np.float32);b=np.zeros((2,t,5),np.float32)
    b[1,:,:]=[100,100,500,400,.99]
    for j in range(17):
        s[1,:,j,0]=150+j+np.linspace(0,20,t);s[1,:,j,1]=180+j;s[1,:,j,2]=.9
    p=tmp_path/'sample.npz';np.savez(p,skeletons=s,boxes=b,image_size=np.array([1920,1080]),fps=np.array(30))
    x=sequence_features(p)
    assert x.shape==(32,93)
    assert np.isfinite(x).all()
    model=MotionTCN(93,5)
    assert model(torch.from_numpy(x.T[None])).shape==(1,5)
