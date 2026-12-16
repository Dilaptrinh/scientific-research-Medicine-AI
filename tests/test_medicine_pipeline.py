import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.schemas.prediction import Classification, Detection
from app.services.medicine_pipeline import MedicinePipeline
from app.services.workflow_artifacts import WorkflowRunArtifacts


class FakeDetector:
    def __init__(self) -> None:
        self.detections: list[Detection] = []

    def detect(
        self,
        image,
        image_id,
        crop_directory=None,
        annotated_image_path=None,
    ):
        crop_directory.mkdir(parents=True, exist_ok=True)
        annotated_image_path.parent.mkdir(parents=True, exist_ok=True)
        crop_path = crop_directory / f"{image_id}_crop_0.jpg"
        assert cv2.imwrite(str(crop_path), image)
        assert cv2.imwrite(str(annotated_image_path), image)
        self.detections = [
            Detection(
                label="medicine",
                confidence=0.93,
                bounding_box=(1, 2, 8, 9),
                crop_path=str(crop_path),
            )
        ]
        return self.detections


class FakeClassifier:
    def __init__(self, label: str) -> None:
        self.label = label

    def classify(self, crop) -> Classification:
        return Classification(label=self.label, confidence=0.88)


class FakeOcr:
    def read(self, crop):
        return SimpleNamespace(text="Thuoc A", confidence=0.91)


class FakeImageRag:
    def search(self, crop):
        return SimpleNamespace(
            status="match",
            threshold=0.75,
            candidates=[
                SimpleNamespace(
                    medicine_name="Medicine A",
                    similarity=0.92,
                    average_similarity=0.89,
                    matched_image_count=3,
                )
            ],
        )


@pytest.mark.parametrize(
    ("label", "expected_step", "expected_artifact"),
    [
        ("vien", "mobilenet", "mobilenet/results.json"),
        ("hop", "ocr", "ocr/results.json"),
    ],
)
def test_pipeline_saves_each_ran_model_output(
    tmp_path: Path,
    label: str,
    expected_step: str,
    expected_artifact: str,
) -> None:
    workflow = WorkflowRunArtifacts(
        tmp_path,
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    )
    pipeline = MedicinePipeline(
        detector=FakeDetector(),
        classifier=FakeClassifier(label),
        ocr=FakeOcr(),
        image_rag=FakeImageRag(),
    )

    results = pipeline.run(np.zeros((12, 12, 3), dtype=np.uint8), workflow.run_id, workflow)

    assert len(results) == 1
    step_keys = [step["key"] for step in workflow.response_data()["steps"]]
    assert step_keys == ["input", "yolo", "type_classification", expected_step]
    output = json.loads((workflow.run_directory / expected_artifact).read_text(encoding="utf-8"))
    assert output[0]["object"] == 1
    assert (workflow.run_directory / "input" / "original.jpg").is_file()
    assert (workflow.run_directory / "yolo" / "detections.jpg").is_file()
    assert (workflow.run_directory / "yolo" / "crops" / f"{workflow.run_id}_crop_0.jpg").is_file()
