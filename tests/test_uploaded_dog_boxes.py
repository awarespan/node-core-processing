from types import SimpleNamespace

import numpy as np
import torch

from node_runtime.detection.visual.multi_dog import detect


def test_mirror_maps_back_and_merges_per_image():
    class Model:
        def predict(self, batch, **kwargs):
            for im in batch:
                w = im.shape[1]
                if im[0, 0, 0]:
                    rows = [[w-15, 1, w-5, 12, .94, 16], [1, 2, 11, 10, .8, 16]]
                else:
                    rows = [[5, 1, 15, 12, .9, 16], [1, 1, 3, 3, .2, 16]]
                yield SimpleNamespace(boxes=SimpleNamespace(data=torch.tensor(rows)))

    images = [np.zeros((15, w, 3), dtype=np.uint8) for w in (50, 80)]
    for image in images:
        image[:, -1] = 255
    assert detect(Model(), []) == []
    for image, boxes in zip(images, detect(Model(), images), strict=True):
        w = image.shape[1]
        assert [b[:4] for b in boxes] == [[5, 1, 15, 12], [w-11, 2, w-1, 10]]
