from dataclasses import dataclass
import os
from pathlib import Path

import cv2
import numpy as np

from app.schemas.prediction import Detection
from app.services.classification import MedicineTypeClassifier
from app.services.detection import YoloDetector
from app.services.ocr import MedicineOcr
from app.services.pill_rag import PillRagService, PillRagResult
from app.services.workflow_artifacts import WorkflowRunArtifacts


@dataclass(frozen=True)
class ObjectResult:
    detection: Detection
    image_rag: PillRagResult | None = None
    ocr_text: str | None = None


class MedicinePipeline:
    """YOLO -> type CNN -> OCR/Image RAG for every detected object."""

    def __init__(
        self,
        detector: YoloDetector,
        classifier: MedicineTypeClassifier,
        ocr: MedicineOcr,
        image_rag: PillRagService,
    ) -> None:
        self.detector = detector
        self.classifier = classifier
        self.ocr = ocr
        self.image_rag = image_rag

    @classmethod
    def from_root(cls, root: Path) -> "MedicinePipeline":
        yolo_path = Path(os.getenv("YOLO_MODEL_PATH", root / "models" / "yolo" / "best.pt"))
        type_model_path = Path(os.getenv(
            "TYPE_MODEL_PATH",
            root / "models" / "final_model.pt",
        ))
        if not yolo_path.is_absolute():
            yolo_path = root / yolo_path
        if not type_model_path.is_absolute():
            type_model_path = root / type_model_path
        return cls(
            detector=YoloDetector(yolo_path),
            classifier=MedicineTypeClassifier(type_model_path),
            ocr=MedicineOcr(),
            image_rag=PillRagService.from_paths(
                root / "data" / "pill_index" / "pills.index",
                root / "data" / "pill_index" / "pills.json",
                knowledge_path=root / "data" / "medicine_knowledge" / "medicines.json",
                result_top_k=3,
            ),
        )

    def run(
        self,
        image: np.ndarray,
        image_id: str,
        workflow: WorkflowRunArtifacts | None = None,
    ) -> list[ObjectResult]:
        if workflow is None:
            detections = self.detector.detect(image, image_id)
        else:
            workflow.write_image("input/original.jpg", image)
            workflow.add_step(
                "input",
                "Ảnh đầu vào",
                "completed",
                "Đã lưu ảnh gốc để đối chiếu với vùng được phát hiện.",
                [workflow.artifact("input/original.jpg", "Mở ảnh gốc")],
            )
            detections = self.detector.detect(
                image,
                image_id,
                crop_directory=workflow.directory("yolo/crops"),
                annotated_image_path=workflow.directory("yolo") / "detections.jpg",
            )

        if workflow is not None:
            detection_outputs = []
            yolo_artifacts = [
                workflow.artifact("input/original.jpg", "Mở ảnh gốc"),
                workflow.artifact("yolo/detections.jpg", "Mở ảnh đã đánh dấu vùng"),
            ]
            for index, detection in enumerate(detections, 1):
                if detection.crop_path is None:
                    raise OSError("YOLO detected an object without saving its crop.")
                crop_relative_path = f"yolo/crops/{Path(detection.crop_path).name}"
                detection_outputs.append({
                    "object": index,
                    "label": detection.label,
                    "confidence": detection.confidence,
                    "bounding_box": detection.bounding_box,
                    "crop": crop_relative_path,
                })
                yolo_artifacts.append(
                    workflow.artifact(crop_relative_path, f"Mở vùng thuốc {index}")
                )
            workflow.write_json("yolo/detections.json", detection_outputs)
            yolo_artifacts.append(
                workflow.artifact("yolo/detections.json", "Xem dữ liệu phát hiện")
            )
            workflow.add_step(
                "yolo",
                "YOLO — tìm và cắt vùng thuốc",
                "completed" if detections else "warning",
                f"Phát hiện {len(detections)} vùng thuốc.",
                yolo_artifacts,
            )

        results: list[ObjectResult] = []
        classifier_outputs: list[dict[str, object]] = []
        ocr_outputs: list[dict[str, object]] = []
        image_matches: list[dict[str, object]] = []
        for index, detection in enumerate(detections, 1):
            crop = cv2.imread(detection.crop_path or "")
            if crop is None:
                raise OSError(f"Could not read YOLO crop: {detection.crop_path}")
            classification = self.classifier.classify(crop)
            classifier_outputs.append({
                "object": index,
                "type": classification.label,
                "confidence": classification.confidence,
            })
            if classification.label in {"hop", "vi"}:
                ocr_result = self.ocr.read(crop)
                ocr_outputs.append({
                    "object": index,
                    "text": ocr_result.text,
                    "confidence": ocr_result.confidence,
                })
                classification = classification.model_copy(
                    update={
                        "ocr_text": ocr_result.text or None,
                        "ocr_confidence": ocr_result.confidence,
                    }
                )
                results.append(ObjectResult(detection.model_copy(
                    update={"classification": classification}
                ), ocr_text=ocr_result.text or None))
            else:
                results.append(ObjectResult(
                    detection.model_copy(update={"classification": classification}),
                    image_rag=self.image_rag.search(crop),
                ))
                image_result = results[-1].image_rag
                if image_result is not None:
                    image_matches.append({
                        "object": index,
                        "status": image_result.status,
                        "threshold": image_result.threshold,
                        "candidates": [
                            {
                                "medicine_name": candidate.medicine_name,
                                "similarity": candidate.similarity,
                                "average_similarity": candidate.average_similarity,
                                "matched_image_count": candidate.matched_image_count,
                            }
                            for candidate in image_result.candidates
                        ],
                    })

        if workflow is not None:
            if classifier_outputs:
                workflow.write_json("classifier/results.json", classifier_outputs)
                workflow.add_step(
                    "type_classification",
                    "Phân loại hộp, vỉ hay viên",
                    "completed",
                    f"Đã phân loại {len(classifier_outputs)} vùng.",
                    [workflow.artifact(
                        "classifier/results.json",
                        "Xem nhãn và độ tin cậy",
                    )],
                )
            if ocr_outputs:
                workflow.write_json("ocr/results.json", ocr_outputs)
                workflow.add_step(
                    "ocr",
                    "Đọc chữ trên bao bì",
                    "completed",
                    f"Đã đọc chữ từ {len(ocr_outputs)} vùng.",
                    [workflow.artifact("ocr/results.json", "Xem kết quả đọc chữ")],
                )
            if image_matches:
                workflow.write_json("mobilenet/results.json", image_matches)
                workflow.add_step(
                    "mobilenet",
                    "MobileNet — tìm ảnh thuốc gần giống",
                    "completed",
                    f"Đã tìm ảnh gần giống cho {len(image_matches)} viên.",
                    [workflow.artifact(
                        "mobilenet/results.json",
                        "Xem danh sách ứng viên và điểm tương đồng",
                    )],
                )
        return results
