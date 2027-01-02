"""CPU review of uploaded images. The live camera path skips these extra passes."""
import numpy as np
import torch
from torchvision.ops import nms


def detect(model, images):
    """Return COCO dog rows in each original image's pixel coordinates."""
    groups = [[] for _ in images]
    if not groups:
        return groups
    for size, mirror in ((416, False), (640, False), (640, True), (960, True)):
        batch = [np.ascontiguousarray(im[:, ::-1]) for im in images] if mirror else images
        results = model.predict(batch, imgsz=size, conf=0.08, classes=[16],
                                device="cpu", verbose=False)
        for image, group, result in zip(images, groups, results, strict=True):
            for row in result.boxes.data.tolist():
                if row[5] != 16 or row[4] < 0.30:
                    continue
                if mirror:
                    width = image.shape[1]
                    row[0], row[2] = width - row[2], width - row[0]
                group.append(row)
    for i, boxes in enumerate(groups):
        if boxes:
            a = torch.tensor(boxes, dtype=torch.float32)
            groups[i] = a[nms(a[:, :4], a[:, 4], 0.43)].tolist()
    return groups
