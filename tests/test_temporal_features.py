"""Synthetic tests for the optional CPU feature cache."""
import tempfile
import unittest
from pathlib import Path

from ml_pipeline.training.temporal_features import cache_path, load_cached_feature
from ml_pipeline.training.temporal_pilot import build_model


class FeatureCacheTests(unittest.TestCase):
    def test_key_changes_with_preprocessing_and_weights(self):
        row = {'sha256': 'a'*64, 'path': 'clip.mp4'}
        first = cache_path('/tmp',row,'b'*64,4,96)
        self.assertNotEqual(first,cache_path('/tmp',row,'b'*64,8,96))
        self.assertNotEqual(first,cache_path('/tmp',row,'c'*64,4,96))
        self.assertNotEqual(first,cache_path('/tmp',row,'b'*64,4,64))

    def test_cached_equivalence_and_invalid_shape(self):
        import numpy as np
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(42)
        model=build_model(frames=4).eval()
        x=torch.randn(1,4,3,64,64)
        row={'sha256':'a'*64,'path':'synthetic.mp4'}
        with tempfile.TemporaryDirectory() as root, torch.no_grad():
            path=cache_path(root,row,'b'*64,4,64)
            np.save(path,model.encode(x)[0].numpy(),allow_pickle=False)
            z=load_cached_feature(root,row,'b'*64,4,64)
            torch.testing.assert_close(model(x),model.classify_features(z.unsqueeze(0)))
            np.save(path,np.zeros((4,575),dtype=np.float32),allow_pickle=False)
            with self.assertRaises(ValueError):
                load_cached_feature(root,row,'b'*64,4,64)
