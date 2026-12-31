from pathlib import Path
import numpy as np
from ml_pipeline.training.prs_skeleton_behavior import subject_features,extract_features,skeleton_path

def test_subject_feature_vector_is_fixed_and_finite():
    t=20;sk=np.zeros((t,17,3),np.float32);box=np.tile([100,100,500,400,.99],(t,1)).astype(np.float32)
    sk[:,:,0]=np.linspace(150,450,t)[:,None];sk[:,:,1]=np.linspace(150,350,t)[:,None];sk[:,:,2]=.9
    feat,geom=subject_features(sk,box,np.array([1920,1080]))
    assert feat.shape==(665,)
    assert geom.shape==(t,5)
    assert np.isfinite(feat).all()

def test_official_prs_skeleton_filename_mapping():
    root=Path('/tmp/prs')
    assert skeleton_path(root,'dog_behavior',{'clip_id':'apt_0001','split':'train'}).name=='apt_0001.npz'
    assert skeleton_path(root,'dog_behavior',{'clip_id':'d001_v01_c001','split':'dev'}).name=='dog_d001_v01_c001.npz'
    assert skeleton_path(root,'interaction',{'clip_id':'d01_p01_v01_c001','split':'train'}).name=='interaction_d01_p01_v01_c001.npz'
