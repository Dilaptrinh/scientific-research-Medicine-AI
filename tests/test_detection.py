from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

from app.services.detection import YoloDetector


class FakeTensor:
    def __init__(self, value) -> None:
        self.value = value

    def cpu(self):
        return self

    def tolist(self):
        return self.value

    def item(self):
        return self.value


class FakeBox:
    xyxy = [FakeTensor([2, 1, 8, 7])]
    cls = [FakeTensor(0)]
    conf = [FakeTensor(0.94)]


class FakeYoloResult:
    boxes = [FakeBox()]

    def __init__(self, image) -> None:
        self._image = image

    def plot(self):
        return self._image


def test_yolo_saves_annotated_image_and_crops_to_run_folder(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image = np.full((10, 10, 3), 255, dtype=np.uint8)

    class FakeModel:
        names = {0: "medicine"}

        def __call__(self, *args, **kwargs):
            assert kwargs["conf"] == 0.1
            return [FakeYoloResult(image)]

    monkeypatch.setitem(
        sys.modules,
        "ultralytics",
        SimpleNamespace(YOLO=lambda model_path: FakeModel()),
    )
    model_path = tmp_path / "best.pt"
    model_path.write_bytes(b"test model")
    crop_directory = tmp_path / "run" / "yolo" / "crops"
    annotated_path = tmp_path / "run" / "yolo" / "detections.jpg"

    detections = YoloDetector(
        model_path=model_path,
        crop_directory=tmp_path / "legacy",
    ).detect(
        image,
        "run-123",
        crop_directory=crop_directory,
        annotated_image_path=annotated_path,
    )

    crop_path = Path(detections[0].crop_path)
    assert detections[0].confidence == 0.94
    assert crop_path.parent == crop_directory
    assert cv2.imread(str(crop_path)).shape[:2] == (6, 6)
    assert cv2.imread(str(annotated_path)).shape[:2] == (10, 10)
    assert not (tmp_path / "legacy").exists()
