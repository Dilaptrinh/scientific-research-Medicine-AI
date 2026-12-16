"""Interactively test each local medicine-recognition workflow stage."""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import socket
import sys
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from app.config import PROJECT_ROOT


MAX_IMAGE_BYTES = 10 * 1024 * 1024
STEPS = ("status", "yolo", "classify", "image-rag", "graph-rag", "text-rag", "pipeline")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Try YOLO, ConvNeXt classification, Image RAG, Graph RAG, and Text RAG."
    )
    parser.add_argument("step", nargs="?", choices=STEPS)
    parser.add_argument(
        "--image",
        help="Local image path or a public HTTP(S) image URL.",
    )
    parser.add_argument("--question", help="Question for Graph RAG/Text RAG/pipeline.")
    parser.add_argument(
        "--medicine",
        action="append",
        help="Medicine name; repeat this option to compare multiple medicines.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def _configured_path(variable: str, default: Path) -> Path:
    path = Path(os.getenv(variable, str(default))).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _validate_public_image_url(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Image URL must use HTTP or HTTPS and include a hostname.")
    if parsed.username or parsed.password:
        raise ValueError("Image URLs containing credentials are not supported.")
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("Image URL contains an invalid port.") from error
    if port not in {None, 80 if parsed.scheme == "http" else 443}:
        raise ValueError("Only standard HTTP/HTTPS ports are supported.")

    addresses = {
        ipaddress.ip_address(result[4][0])
        for result in socket.getaddrinfo(
            parsed.hostname,
            port or (80 if parsed.scheme == "http" else 443),
            type=socket.SOCK_STREAM,
        )
    }
    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("Image URL must resolve only to public IP addresses.")


class _PublicRedirectHandler(HTTPRedirectHandler):
    def redirect_request(
        self,
        request: Any,
        file_pointer: Any,
        code: int,
        message: str,
        headers: Any,
        new_url: str,
    ) -> Any:
        target = urljoin(request.full_url, new_url)
        _validate_public_image_url(target)
        return super().redirect_request(
            request, file_pointer, code, message, headers, target
        )


def _download_image(url: str) -> bytes:
    _validate_public_image_url(url)
    request = Request(
        url,
        headers={
            "Accept": "image/*",
            "User-Agent": "medicine-ai-research/0.1",
        },
    )
    opener = build_opener(_PublicRedirectHandler())
    with opener.open(request, timeout=15) as response:
        _validate_public_image_url(response.geturl())
        content_length = response.headers.get("Content-Length")
        if content_length and content_length.isdigit():
            if int(content_length) > MAX_IMAGE_BYTES:
                raise ValueError("Image URL response exceeds the 10 MB limit.")
        data = response.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Image URL response exceeds the 10 MB limit.")
    return data


def _read_image(image_input: str):
    import cv2
    import numpy as np

    value = image_input.strip().strip('"')
    if not value:
        raise ValueError("Image path or URL cannot be empty.")
    if value.lower().startswith(("http://", "https://")):
        content = _download_image(value)
    else:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.is_file():
            raise FileNotFoundError(f"Image was not found: {path}")
        if path.stat().st_size > MAX_IMAGE_BYTES:
            raise ValueError("Image file exceeds the 10 MB limit.")
        content = path.read_bytes()

    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Input could not be decoded as an image.")
    return image


def _ask_image(args: argparse.Namespace):
    image_input = args.image or input("Đường dẫn ảnh hoặc URL ảnh công khai: ").strip()
    return _read_image(image_input)


def _ask_question(args: argparse.Namespace) -> str:
    question = (args.question or input("Câu hỏi: ")).strip()
    if not question:
        raise ValueError("Question cannot be empty.")
    return question


def _graph_service():
    from app.services.graph_rag import GraphRagService

    graph_directory = PROJECT_ROOT / "docs" / "graph-neo4j"
    return GraphRagService.from_csv(
        graph_directory / "support.csv",
        conflict_path=graph_directory / "conflict.csv",
    )


def _text_rag_service():
    from app.services.text_rag import TextRagService

    index_directory = PROJECT_ROOT / "data" / "text_index"
    return TextRagService.from_paths(
        index_path=index_directory / "text.index",
        metadata_path=index_directory / "text.json",
    )


def _pill_rag_service(top_k: int):
    from app.services.pill_rag import PillRagService

    index_directory = PROJECT_ROOT / "data" / "pill_index"
    return PillRagService.from_paths(
        index_path=index_directory / "pills.index",
        metadata_path=index_directory / "pills.json",
        checkpoint_path=None,
        knowledge_path=PROJECT_ROOT / "data" / "medicine_knowledge" / "medicines.json",
        result_top_k=top_k,
    )


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def _print_status() -> None:
    from app.services.pill_embedding import resolve_checkpoint_path

    yolo_path = _configured_path(
        "YOLO_MODEL_PATH", PROJECT_ROOT / "models" / "yolo" / "best.pt"
    )
    classifier_path = _configured_path(
        "TYPE_MODEL_PATH",
        PROJECT_ROOT / "models" / "final_model.pt",
    )
    embedding_path = resolve_checkpoint_path()
    paths = {
        "YOLO detector": yolo_path,
        "Nhut ConvNeXt type classifier (hop/vi/vien)": classifier_path,
        "MobileNet pill embedding": embedding_path,
        "Image RAG index": PROJECT_ROOT / "data" / "pill_index" / "pills.index",
        "Image RAG metadata": PROJECT_ROOT / "data" / "pill_index" / "pills.json",
        "Text RAG index": PROJECT_ROOT / "data" / "text_index" / "text.index",
        "Text RAG metadata": PROJECT_ROOT / "data" / "text_index" / "text.json",
        "Graph support CSV": PROJECT_ROOT / "docs" / "graph-neo4j" / "support.csv",
        "Graph conflict CSV": PROJECT_ROOT / "docs" / "graph-neo4j" / "conflict.csv",
    }
    for label, path in paths.items():
        exists = bool(path and path.is_file())
        print(f"{label}: {'OK' if exists else 'MISSING'}")
        print(f"  {path or 'No checkpoint found'}")


def _run_yolo(image: Any) -> list[Any]:
    from app.services.detection import YoloDetector

    detector = YoloDetector(
        model_path=_configured_path(
            "YOLO_MODEL_PATH", PROJECT_ROOT / "models" / "yolo" / "best.pt"
        ),
        crop_directory=PROJECT_ROOT / "data" / "processed",
    )
    detections = detector.detect(image, f"cli_{uuid.uuid4().hex[:12]}")
    _print_json(
        [
            {
                "label": item.label,
                "confidence": item.confidence,
                "bounding_box": item.bounding_box,
                "crop_path": item.crop_path,
            }
            for item in detections
        ]
    )
    if not detections:
        print("YOLO không phát hiện vật thể nào.")
    return detections


def _run_classifier(image: Any) -> None:
    from app.services.classification import MedicineTypeClassifier

    classifier_path = _configured_path(
        "TYPE_MODEL_PATH",
        PROJECT_ROOT / "models" / "final_model.pt",
    )
    classifier = MedicineTypeClassifier(classifier_path)
    result = classifier.classify(image)
    _print_json({"type": result.label, "confidence": result.confidence})


def _run_image_rag(image: Any, top_k: int) -> list[str]:
    service = _pill_rag_service(top_k)
    result = service.search(image)
    _print_json(
        {
            "status": result.status,
            "threshold": result.threshold,
            "answer": result.answer,
            "candidates": [
                {
                    "medicine_id": candidate.medicine_id,
                    "medicine_name": candidate.medicine_name,
                    "similarity": candidate.similarity,
                    "average_similarity": candidate.average_similarity,
                    "matched_image_count": candidate.matched_image_count,
                    "knowledge": (
                        candidate.knowledge.__dict__
                        if candidate.knowledge is not None
                        else None
                    ),
                }
                for candidate in result.candidates
            ],
        }
    )
    return [candidate.medicine_name for candidate in result.candidates]


def _run_graph_rag(question: str, medicines: list[str] | None = None) -> list[str]:
    graph = _graph_service()
    names = medicines or graph.mentioned_medicines(question)
    print("Thuốc được tra:", ", ".join(names) if names else "chưa nhận ra tên thuốc")
    print(graph.context_for(names))
    return names


def _run_text_rag(question: str, medicines: list[str] | None = None) -> None:
    service = _text_rag_service()
    names = medicines or []
    queries = names or [None]
    for medicine in queries:
        answer, matched_name, source = service.answer(question, medicine)
        print(f"\nThuốc: {matched_name or medicine or 'không lọc theo thuốc'}")
        print(f"Kết quả Text RAG:\n{answer}")
        if source:
            print(f"Nguồn: {source}")


def _run_pipeline(image: Any, question: str) -> None:
    from app.services.medicine_pipeline import MedicinePipeline

    pipeline = MedicinePipeline.from_root(PROJECT_ROOT)
    results = pipeline.run(image, f"cli_{uuid.uuid4().hex[:12]}")
    if not results:
        print("YOLO không phát hiện vật thể; các bước phân loại/RAG phía sau chưa chạy.")
        return

    medicine_names: list[str] = []
    graph = _graph_service()
    for index, result in enumerate(results, start=1):
        classification = result.detection.classification
        print(
            f"\nVật thể {index}: YOLO={result.detection.confidence:.3f}; "
            f"ConvNeXt={classification.label} ({classification.confidence:.3f})"
        )
        if result.ocr_text:
            print(f"OCR: {result.ocr_text}")
            medicine_names.extend(graph.mentioned_medicines(result.ocr_text))
        if result.image_rag:
            candidates = [
                {
                    "medicine_name": candidate.medicine_name,
                    "similarity": candidate.similarity,
                }
                for candidate in result.image_rag.candidates
            ]
            _print_json(candidates)
            medicine_names.extend(
                candidate["medicine_name"] for candidate in candidates
            )

    unique_names = list(dict.fromkeys(medicine_names))
    graph_names = unique_names or graph.mentioned_medicines(question)
    if not graph_names:
        print("Chưa nhận ra tên thuốc từ OCR/Image RAG; bỏ qua Text RAG để tránh kết quả lệch.")
        return
    print("\n" + graph.context_for(graph_names))
    _run_text_rag(question, graph_names)


def _select_step(step: str | None) -> str:
    if step:
        return step
    print("Chọn công đoạn muốn thử:")
    for index, name in enumerate(STEPS, start=1):
        print(f"{index}. {name}")
    choice = input("Số thứ tự: ").strip()
    if not choice.isdigit() or not 1 <= int(choice) <= len(STEPS):
        raise ValueError("Lựa chọn không hợp lệ.")
    return STEPS[int(choice) - 1]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    try:
        step = _select_step(args.step)
        if step == "status":
            _print_status()
            return
        if args.top_k <= 0:
            raise ValueError("--top-k must be positive.")
        if step in {"graph-rag", "text-rag"}:
            question = _ask_question(args)
            names = args.medicine
            if step == "graph-rag":
                _run_graph_rag(question, names)
            else:
                if names is None:
                    names = _graph_service().mentioned_medicines(question)
                _run_text_rag(question, names)
            return

        image = _ask_image(args)
        if step == "yolo":
            _run_yolo(image)
        elif step == "classify":
            _run_classifier(image)
        elif step == "image-rag":
            _run_image_rag(image, args.top_k)
        else:
            _run_pipeline(image, _ask_question(args))
    except (OSError, RuntimeError, ValueError) as error:
        print(f"\nLỖI: {error}", file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
