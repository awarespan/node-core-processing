from types import SimpleNamespace

import numpy as np

from node_runtime.detection.visual.ensemble import VisualEnsembleDetector
from node_runtime.detection.visual.multi_dog import detect_dogs_multi_scale
from shared.models.events import Detection


class FakeBoxes:
    def __init__(self, rows):
        self.data = rows


class FakeModel:
    def __init__(self):
        self.calls = []

    def predict(self, images, *, imgsz, conf, classes, device, verbose):
        self.calls.append((imgsz, conf, classes, device, verbose))
        if imgsz == 416:
            rows = [
                [10, 10, 80, 80, 0.72, 16],
                [180, 20, 260, 100, 0.61, 16],
            ]
        else:
            rows = [
                [11, 11, 79, 79, 0.91, 16],
                [190, 25, 270, 105, 0.82, 16],
            ]
        return [SimpleNamespace(boxes=FakeBoxes(rows)) for _ in images]


def test_multi_scale_dog_boxes_are_deduplicated_and_sorted():
    model = FakeModel()
    image = np.zeros((300, 300, 3), dtype=np.uint8)
    boxes = detect_dogs_multi_scale(model, [image])[0]

    assert [call[0] for call in model.calls] == [416, 640]
    assert len(boxes) == 2
    assert boxes[0][4] == 0.91
    assert boxes[1][4] == 0.82
    assert all(int(box[5]) == 16 for box in boxes)


def test_ensemble_uses_extra_dog_pass_only_for_uploaded_images(monkeypatch):
    import node_runtime.detection.visual.multi_dog as multi_dog

    extra_rows = [[10, 10, 80, 80, 0.91, 16], [180, 20, 260, 100, 0.82, 16]]
    calls = []
    monkeypatch.setattr(
        multi_dog,
        "detect_dogs_multi_scale",
        lambda model, images: calls.append(len(images)) or [extra_rows],
    )

    class Detector:
        model_path = "general.pt"
        model_id = "general"
        allowed_labels = {"person", "dog"}
        model = object()
        last_inference_error = None

        def infer(self, frame):
            return frame.copy(), [Detection("dog", 0.7, (10, 10, 80, 80))]

    frame = np.zeros((300, 300, 3), dtype=np.uint8)
    ensemble = VisualEnsembleDetector([Detector()])

    _, live_detections = ensemble.infer(frame, uploaded=False)
    assert len([d for d in live_detections if d.label == "dog"]) == 1
    assert calls == []

    _, upload_detections = ensemble.infer(frame, uploaded=True)
    dogs = [d for d in upload_detections if d.label == "dog"]
    assert len(dogs) == 2
    assert calls == [1]
    assert ensemble.last_inference_error is None


def test_detector_inference_failure_is_not_reported_as_empty_observation():
    import numpy as np

    from node_runtime.detection.visual.detector import VisualDetector

    detector = VisualDetector.__new__(VisualDetector)
    detector.enabled = True
    detector.model_path = "fake-model.pt"
    detector.imgsz = 640
    detector.conf = 0.4
    detector.allowed_labels = set()

    class BrokenModel:
        names = {0: "person"}

        def predict(self, *args, **kwargs):
            raise RuntimeError("synthetic inference failure")

    detector.model = BrokenModel()
    _, detections = detector.infer(np.zeros((32, 32, 3), dtype=np.uint8))

    assert detections == []
    assert detector.last_inference_error == "synthetic inference failure"
