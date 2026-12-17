import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np
import pytest

from app.services import detection, pill_rag
from app.services import human_confirmation as confirmation
from app.services.workflow_artifacts import (
    WorkflowRunArtifacts,
    resolve_workflow_artifact,
)


def _encoded_image() -> bytes:
    success, encoded = cv2.imencode(
        ".jpg",
        np.full((40, 40, 3), 180, dtype=np.uint8),
    )
    assert success
    return encoded.tobytes()


def test_confirmation_workflow_enforces_both_human_gates(
    tmp_path,
    monkeypatch,
) -> None:
    calls = {"llm": 0, "text_rag": 0}
    image_path = tmp_path / "data" / "pill_dataset" / "reference.jpg"
    image_path.parent.mkdir(parents=True)
    assert cv2.imwrite(
        str(image_path),
        np.full((32, 32, 3), 220, dtype=np.uint8),
    )
    second_image_path = image_path.parent / "reference-2.jpg"
    assert cv2.imwrite(
        str(second_image_path),
        np.full((32, 32, 3), 200, dtype=np.uint8),
    )
    metadata_path = tmp_path / "data" / "pill_index" / "pills.json"
    metadata_path.parent.mkdir(parents=True)
    metadata_path.write_text(
        json.dumps([{
            "image_path": "data/pill_dataset/reference.jpg",
            "medicine_id": "medicine-1",
            "medicine_name": "Dataset Medicine 001",
            "source_document_id": None,
        }, {
            "image_path": "data/pill_dataset/reference-2.jpg",
            "medicine_id": "medicine-1",
            "medicine_name": "Dataset Medicine 001",
            "source_document_id": None,
        }]),
        encoding="utf-8",
    )

    class FakeDetector:
        def __init__(self, model_path):
            pass

        def detect(
            self,
            image,
            image_id,
            crop_directory=None,
            annotated_image_path=None,
        ):
            crop_directory.mkdir(parents=True, exist_ok=True)
            annotated_image_path.parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(annotated_image_path), image)
            detections = []
            for index in range(2):
                crop_path = crop_directory / f"{image_id}_crop_{index}.jpg"
                assert cv2.imwrite(str(crop_path), image)
                detections.append(SimpleNamespace(
                    label="object",
                    confidence=0.9,
                    bounding_box=(0, 0, 40, 40),
                    crop_path=str(crop_path),
                ))
            return detections

    class FakeClassifier:
        def __init__(self, model_path):
            pass

        def classify(self, image):
            return SimpleNamespace(label="vien", confidence=0.95)

    class FakeImageRag:
        def search(self, image):
            return SimpleNamespace(
                threshold=0.75,
                candidates=[
                    SimpleNamespace(
                        medicine_id="medicine-1",
                        medicine_name="Dataset Medicine 001",
                        similarity=0.91,
                    )
                ],
            )

    class FakePillRag:
        @classmethod
        def from_paths(cls, **kwargs):
            return FakeImageRag()

    class FakeTextRag:
        @classmethod
        def from_paths(cls, **kwargs):
            return cls()

        def answer(self, question, medicine_name):
            calls["text_rag"] += 1
            return "Indication from local data.", "Medicine", "guide.pdf"

    class FakeGraph:
        @classmethod
        def from_csv(cls, *args, **kwargs):
            return cls()

        def context_for(self, medicine_names):
            return "No graph relations."

        def conflict_relation(self, first, second):
            return None

    class FakeDeepSeek:
        model = "test-model"

        def __init__(self):
            pass

        def generate_from_context(
            self,
            question,
            context,
            history,
            additional_instruction=None,
            on_request=None,
        ):
            calls["llm"] += 1
            assert "Medicine" in context
            if on_request is not None:
                on_request({"model": self.model, "messages": []})
            return "Final answer."

    monkeypatch.setattr(detection, "YoloDetector", FakeDetector)
    monkeypatch.setattr(
        "app.services.classification.MedicineTypeClassifier",
        FakeClassifier,
    )
    monkeypatch.setattr(pill_rag, "PillRagService", FakePillRag)
    monkeypatch.setattr(
        "app.services.text_rag.TextRagService",
        FakeTextRag,
    )
    monkeypatch.setattr(
        "app.services.graph_rag.GraphRagService",
        FakeGraph,
    )
    monkeypatch.setattr(
        "app.services.deepseek_chat.DeepSeekChatService",
        FakeDeepSeek,
    )

    conversation_id = uuid4().hex
    started = confirmation.start_yolo_confirmation(
        tmp_path,
        conversation_id,
        "Thuốc này là gì?",
        [],
        _encoded_image(),
    )
    assert started["stage"] == "awaiting_crop_confirmation"
    assert len(started["crops"]) == 2
    assert resolve_workflow_artifact(
        tmp_path,
        conversation_id,
        started["run_id"],
        "yolo/crops/" + Path(started["crops"][0]["url"]).name,
    ).is_file()

    with pytest.raises(ValueError, match="chưa đến bước xác nhận thuốc"):
        confirmation.confirm_medicine_matches(
            tmp_path,
            conversation_id,
            started["run_id"],
            [{"group_id": 1, "selection": "medicine-1"}],
        )
    assert calls == {"llm": 0, "text_rag": 0}

    mobile = confirmation.confirm_yolo_crops(
        tmp_path,
        conversation_id,
        started["run_id"],
        [
            {"crop_id": 1, "group_id": 1},
            {"crop_id": 2, "group_id": 1},
        ],
    )
    assert mobile["stage"] == "awaiting_medicine_confirmation"
    assert len(mobile["groups"]) == 1
    assert mobile["groups"][0]["crop_ids"] == [1, 2]
    assert len(mobile["groups"][0]["candidates"]) == 1
    assert len(mobile["groups"][0]["candidates"][0]["image_urls"]) == 2
    assert resolve_workflow_artifact(
        tmp_path,
        conversation_id,
        started["run_id"],
        "mobilenet/references/group_1_candidate_1_1.jpg",
    ).is_file()
    assert resolve_workflow_artifact(
        tmp_path,
        conversation_id,
        started["run_id"],
        "mobilenet/references/group_1_candidate_1_2.jpg",
    ).is_file()

    with pytest.raises(ValueError, match="không thuộc top ứng viên"):
        confirmation.confirm_medicine_matches(
            tmp_path,
            conversation_id,
            started["run_id"],
            [{"group_id": 1, "selection": "unlisted-medicine"}],
        )
    assert calls == {"llm": 0, "text_rag": 0}

    completed = confirmation.confirm_medicine_matches(
        tmp_path,
        conversation_id,
        started["run_id"],
        [{"group_id": 1, "selection": "medicine-1"}],
    )
    assert completed["stage"] == "completed"
    assert completed["answer"] == "Final answer."
    assert completed["candidate_combinations"][0]["medicine_names"] == [
        "Medicine"
    ]
    assert calls == {"llm": 1, "text_rag": 1}


def test_crop_confirmation_requires_every_crop_and_keeps_one(
    tmp_path,
    monkeypatch,
) -> None:
    class FakeDetector:
        def __init__(self, model_path):
            pass

        def detect(self, image, image_id, crop_directory=None, annotated_image_path=None):
            crop_directory.mkdir(parents=True, exist_ok=True)
            annotated_image_path.parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(annotated_image_path), image)
            crop_path = crop_directory / f"{image_id}_crop_0.jpg"
            assert cv2.imwrite(str(crop_path), image)
            return [SimpleNamespace(
                label="object",
                confidence=0.9,
                bounding_box=(0, 0, 40, 40),
                crop_path=str(crop_path),
            )]

    monkeypatch.setattr(detection, "YoloDetector", FakeDetector)
    conversation_id = uuid4().hex
    started = confirmation.start_yolo_confirmation(
        tmp_path,
        conversation_id,
        "Thuốc này là gì?",
        [],
        _encoded_image(),
    )
    with pytest.raises(ValueError, match="lựa chọn cho từng phần ảnh"):
        confirmation.confirm_yolo_crops(
            tmp_path,
            conversation_id,
            started["run_id"],
            [],
        )


def test_cancelling_confirmation_releases_pending_chat_gate(tmp_path) -> None:
    conversation_id = uuid4().hex
    workflow = WorkflowRunArtifacts(tmp_path, conversation_id)
    state = {
        "stage": "awaiting_crop_confirmation",
        "question": "Thuốc này là gì?",
        "history": [],
        "crops": [],
        "groups": [],
    }
    state_path = workflow.write_json("confirmation/state.json", state)
    workflow.add_step(
        "confirmation",
        "Chờ xác nhận các phần ảnh",
        "warning",
        "Đang chờ xác nhận.",
        [workflow.artifact(
            "confirmation/state.json",
            "Xem trạng thái xác nhận",
        )],
    )

    assert confirmation.pending_confirmation_stage(
        tmp_path,
        conversation_id,
    ) == "awaiting_crop_confirmation"

    cancelled = confirmation.cancel_confirmation(
        tmp_path,
        conversation_id,
        workflow.run_id,
    )

    assert cancelled["stage"] == "cancelled"
    assert json.loads(state_path.read_text(encoding="utf-8"))["stage"] == "cancelled"
    assert confirmation.pending_confirmation_stage(
        tmp_path,
        conversation_id,
    ) is None
