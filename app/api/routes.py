import logging
import json
import os
from pathlib import Path
import re
from typing import Any
import unicodedata
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from app import config
from app.web import chat_page, local_chat_page

from app.schemas.rag import (
    CancelConfirmationRequest,
    ConfirmCropsRequest,
    ConfirmMedicineMatchesRequest,
    FullRagResponse,
    GeminiVisionResponse,
    PillRagResponse,
    RagCandidateResponse,
    RagKnowledgeResponse,
    TextRagRequest,
    TextRagResponse,
)
from app.schemas.prediction import PredictionResponse
from app.services.graph_rag import GraphRagService
from app.services.medicine_combinations import (
    rank_medicine_combinations as _rank_medicine_combinations,
)
from app.services.semantic_intent_router import (
    IntentRoutingError,
    classify_intent,
)
from app.services.workflow_artifacts import (
    WorkflowRunArtifacts,
    clear_workflow_runs,
    previous_image_candidates,
    previous_image_text_sources,
    resolve_workflow_artifact,
)
from app.services.human_confirmation import (
    cancel_confirmation,
    confirm_medicine_matches,
    confirm_yolo_crops,
    pending_confirmation_stage,
    start_yolo_confirmation,
)

logger = logging.getLogger(__name__)

router = APIRouter()
MAX_GEMINI_IMAGE_BYTES = 10 * 1024 * 1024
MAX_SPEECH_AUDIO_BYTES = 12 * 1024 * 1024
INTENT_LABELS = {
    "greeting": "Lời chào",
    "medicine_list": "Tra cứu thuốc theo công dụng",
    "medicine_lookup": "Tra cứu thông tin thuốc",
    "general_chat": "Trò chuyện thông thường",
}
PACKAGING_QUESTION_TERMS = (
    "hộp",
    "hop",
    "bao bì",
    "bao bi",
    "màu",
    "mau",
    "vỏ thuốc",
    "vo thuoc",
    "mặt trước",
    "mat truoc",
    "mặt sau",
    "mat sau",
)
MEDICINE_REFERENCE_TERMS = (
    "thuoc nay",
    "thuoc do",
    "vien nay",
    "vien thuoc nay",
    "loai nay",
    "loai thuoc nay",
    "thuoc trong anh",
    "thuoc vua nhan dien",
    "thuoc tren",
    "tom lai",
)
MEDICINE_SAFETY_TERMS = (
    "tuong tac",
    "xung dot",
    "uong cung",
    "dung chung",
    "han che uong",
    "khong hop",
    "khong nen uong",
    "khong uong",
    "khong dung",
    "chong chi dinh",
    "tac dung phu",
    "di ung",
)
SOURCE_QUESTION_TERMS = (
    "nguon",
    "trich dan",
    "trich dau",
    "tai lieu",
    "o dau",
    "tu dau",
)


def _is_packaging_question(question: str) -> bool:
    normalized = question.casefold()
    return any(term in normalized for term in PACKAGING_QUESTION_TERMS)


def _contains_normalized_term(question: str, terms: tuple[str, ...]) -> bool:
    normalized_question = f" {_normalize_follow_up_text(question)} "
    return any(f" {term} " in normalized_question for term in terms)


def _is_source_question(question: str) -> bool:
    return _contains_normalized_term(question, SOURCE_QUESTION_TERMS)


def _normalize_follow_up_text(value: str) -> str:
    normalized = unicodedata.normalize(
        "NFKD",
        value.casefold().replace("đ", "d"),
    )
    normalized = "".join(
        char for char in normalized if not unicodedata.combining(char)
    )
    return re.sub(r"[^a-z0-9]+", " ", normalized).strip()


def _is_image_source(source: str) -> bool:
    return _normalize_follow_up_text(source).startswith("anh ")


def _previous_assistant_medicine_names(
    history: list[dict[str, Any]],
) -> list[str]:
    last_assistant_message = next(
        (
            message
            for message in reversed(history)
            if message.get("role") == "model"
        ),
        None,
    )
    if last_assistant_message is None:
        return []
    parts = last_assistant_message.get("parts")
    if not isinstance(parts, list):
        return []

    assistant_text = "\n".join(
        part["text"]
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    )
    names = []
    seen: set[str] = set()
    for bold_text in re.findall(r"\*\*([^*]+)\*\*", assistant_text):
        names_in_bold = re.split(
            r"\s+(?:và|and)\s+|,\s*",
            bold_text,
            flags=re.IGNORECASE,
        )
        for name in names_in_bold:
            name = name.strip()
            normalized_name = name.casefold()
            if name and normalized_name not in seen:
                names.append(name)
                seen.add(normalized_name)
    return names


def _is_medicine_candidate_follow_up(
    question: str,
    history: list[dict[str, Any]],
) -> bool:
    normalized_question = f" {_normalize_follow_up_text(question)} "
    if any(
        f" {term} " in normalized_question
        for term in (*MEDICINE_REFERENCE_TERMS, *MEDICINE_SAFETY_TERMS)
    ):
        return True

    question_words = normalized_question.split()
    if (
        len(question_words) > 8
        or not question_words
        or question_words[0] not in {"co", "khong", "da", "chua", "roi", "vang"}
    ):
        return False

    last_assistant_message = next(
        (
            message
            for message in reversed(history)
            if message.get("role") == "model"
        ),
        None,
    )
    if last_assistant_message is None:
        return False
    parts = last_assistant_message.get("parts")
    if not isinstance(parts, list):
        return False
    assistant_text = "\n".join(
        part["text"]
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    )
    normalized_assistant_text = _normalize_follow_up_text(assistant_text)
    return (
        "?" in assistant_text
        and any(
            term in normalized_assistant_text
            for term in ("thuoc", "tieu chay", "sot", "phan", "dau bung")
        )
    )


def _medicine_name_hint(question: str) -> str | None:
    match = re.search(
        r"(?:thuốc tên|thuốc có tên(?: là)?|tên là|gọi là)\s+([\w-]+)",
        question.casefold(),
    )
    return match.group(1) if match else None


def _is_medicine_name_recall_question(question: str) -> bool:
    normalized = question.casefold()
    explicit_list_terms = ("liệt kê", "danh sách", "các loại", "những thuốc nào")
    return (
        _medicine_name_hint(question) is not None
        and not any(term in normalized for term in explicit_list_terms)
    )


def _is_explicit_medicine_list_question(question: str) -> bool:
    normalized_question = f" {_normalize_follow_up_text(question)} "
    list_terms = (
        "liet ke",
        "danh sach",
        "cac loai",
        "ke ten",
        "nhung thuoc nao",
    )
    return (
        " thuoc " in normalized_question
        and any(f" {term} " in normalized_question for term in list_terms)
    )


@router.get("/chat", include_in_schema=False)
def chat() -> object:
    return chat_page()


@router.get("/local-chat", include_in_schema=False)
def local_chat() -> object:
    return local_chat_page()


def _text_rag_service():
    from app.services.text_rag import TextRagService

    return TextRagService.from_paths(
        index_path=Path("data/text_index/text.index"),
        metadata_path=Path("data/text_index/text.json"),
    )


def _graph_rag_context(medicine_name: str | None) -> str:
    from app.services.graph_rag import GraphRagService

    return GraphRagService.from_csv(
        Path("docs/graph-neo4j/support.csv")
    ).context(medicine_name)


def _local_image_results(decoded: object, root: Path) -> list[tuple[object, object]]:
    import cv2

    from app.services.detection import YoloDetector
    from app.services.pill_rag import PillRagService

    detections = YoloDetector(
        Path(os.getenv("YOLO_MODEL_PATH", root / "models" / "yolo" / "best.pt"))
    ).detect(decoded, uuid4().hex)
    if not detections:
        raise RuntimeError("YOLO không phát hiện được viên thuốc trong ảnh.")

    image_rag = PillRagService.from_paths(
        index_path=root / "data" / "pill_index" / "pills.index",
        metadata_path=root / "data" / "pill_index" / "pills.json",
        knowledge_path=root / "data" / "medicine_knowledge" / "medicines.json",
        result_top_k=3,
    )
    results = []
    for detection in detections:
        crop = cv2.imread(detection.crop_path or "")
        if crop is None:
            continue
        results.append((detection, image_rag.search(crop)))
    if not results:
        raise RuntimeError("Image RAG không đọc được vùng thuốc do YOLO tạo ra.")
    return results


def _select_local_predictions(
    results: list[tuple[object, object]],
) -> tuple[list[object], list[str]]:
    from app.services.graph_rag import GraphRagService

    graph = GraphRagService.from_csv(Path("docs/graph-neo4j/support.csv"))
    selected = [
        result.candidates[0] if result.candidates else None
        for _, result in results
    ]
    warnings: list[str] = []
    for index, (_, result) in enumerate(results):
        if not result.candidates:
            continue
        best = selected[index]
        best_score = best.similarity if best else -1
        for candidate in result.candidates[1:]:
            support_count = sum(
                graph.supports(candidate.medicine_name, other.medicine_name)
                for position, other in enumerate(selected)
                if position != index and other is not None
            )
            adjusted_score = candidate.similarity + 0.05 * support_count
            if adjusted_score > best_score:
                best = candidate
                best_score = adjusted_score
                warnings.append(
                    f"Crop {index + 1}: Graph RAG chuyển sang "
                    f"{candidate.medicine_name} trong top-3."
                )
        selected[index] = best

    names = [candidate.medicine_name for candidate in selected if candidate]
    if len(names) > 1 and not graph.relations_between(names):
        warnings.append(
            "Graph RAG không tìm thấy quan hệ hỗ trợ giữa các thuốc được chọn; "
            "giữ thứ hạng Image RAG và cần xác minh thêm."
        )
    return selected, warnings


def _prediction_payload(
    index: int,
    result: object,
    candidate: object | None,
) -> dict[str, object]:
    if candidate is None:
        top_k = []
    else:
        top_k = [
            {"medicine_name": item.medicine_name, "similarity": item.similarity}
            for item in result.candidates
        ]
    return {
        "crop": index + 1,
        "medicine_name": candidate.medicine_name if candidate else None,
        "similarity": candidate.similarity if candidate else None,
        "top_k": top_k,
    }


def _graph_rag_service(root: Path):
    graph_dir = root / "docs" / "graph-neo4j"
    return GraphRagService.from_csv(
        graph_dir / "support.csv",
        conflict_path=graph_dir / "conflict.csv",
    )


def _known_conflicts_between_groups(
    candidate_groups: list[list[dict[str, object]]],
    graph: GraphRagService,
) -> list[str]:
    warnings: list[str] = []
    seen: set[frozenset[str]] = set()
    for index, first_group in enumerate(candidate_groups):
        for second_group in candidate_groups[index + 1:]:
            for first in first_group:
                for second in second_group:
                    first_name = str(first["medicine_name"])
                    second_name = str(second["medicine_name"])
                    relation = graph.conflict_relation(first_name, second_name)
                    if relation is None:
                        continue
                    pair = frozenset({
                        first_name.casefold(),
                        second_name.casefold(),
                    })
                    if pair in seen:
                        continue
                    seen.add(pair)
                    warnings.append(
                        f"Có thông tin cho thấy hai thuốc gợi ý này có thể ảnh hưởng "
                        f"lẫn nhau nếu cả hai tên đều đúng: "
                        f"{relation.medicine} ↔ {relation.conflicts_with}: "
                        f"{relation.reason}"
                    )
    return warnings


def _parse_chat_history(raw_history: str) -> list[dict[str, Any]]:
    try:
        history = json.loads(raw_history)
    except json.JSONDecodeError as error:
        raise HTTPException(status_code=400, detail="Chat history must be valid JSON.") from error
    if not isinstance(history, list):
        raise HTTPException(status_code=400, detail="Chat history must be a JSON array.")

    parsed: list[dict[str, Any]] = []
    for message in history[-10:]:
        if not isinstance(message, dict) or message.get("role") not in {"user", "model"}:
            raise HTTPException(status_code=400, detail="Chat history contains an invalid role.")
        parts = message.get("parts")
        if not isinstance(parts, list) or not all(
            isinstance(part, dict) and isinstance(part.get("text"), str)
            for part in parts
        ):
            raise HTTPException(status_code=400, detail="Chat history contains invalid parts.")
        parsed.append({
            "role": message["role"],
            "parts": [{"text": part["text"]} for part in parts],
        })
    return parsed


def _parse_medicine_candidates(raw_candidates: str) -> list[str]:
    try:
        candidates = json.loads(raw_candidates)
    except json.JSONDecodeError as error:
        raise HTTPException(
            status_code=400,
            detail="Conversation medicine candidates must be valid JSON.",
        ) from error
    if not isinstance(candidates, list) or len(candidates) > 10:
        raise HTTPException(
            status_code=400,
            detail="Conversation medicine candidates must be an array of at most 10 names.",
        )

    parsed: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, str) or not candidate.strip() or len(candidate) > 160:
            raise HTTPException(
                status_code=400,
                detail="Conversation medicine candidates contain an invalid name.",
            )
        name = candidate.strip()
        key = name.casefold()
        if key not in seen:
            parsed.append(name)
            seen.add(key)
    return parsed


@router.post("/medicine-workflow/start")
async def start_medicine_workflow(
    question: str = Form(...),
    image: UploadFile = File(...),
    history: str = Form("[]"),
    conversation_id: str = Form(""),
) -> dict[str, Any]:
    question = question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be empty.")
    parsed_history = _parse_chat_history(history)
    root = Path(__file__).resolve().parents[2]
    if not conversation_id:
        conversation_id = uuid4().hex
    if not re.fullmatch(r"[0-9a-f]{32}", conversation_id):
        raise HTTPException(status_code=422, detail="Invalid conversation id.")
    if pending_confirmation_stage(root, conversation_id):
        raise HTTPException(
            status_code=409,
            detail="Hoàn tất hoặc xóa bước xác nhận đang chờ trước khi gửi ảnh khác.",
        )
    if image.content_type and not image.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Uploaded file is not an image.")
    content = await image.read(MAX_GEMINI_IMAGE_BYTES + 1)
    if len(content) > MAX_GEMINI_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB.")
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    try:
        return await run_in_threadpool(
            start_yolo_confirmation,
            root,
            conversation_id,
            question,
            parsed_history,
            content,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (FileNotFoundError, ImportError, RuntimeError, OSError) as error:
        logger.warning("Could not start image confirmation: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.post("/medicine-workflow/confirm-crops")
async def confirm_medicine_crops(
    request: ConfirmCropsRequest,
) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    try:
        return await run_in_threadpool(
            confirm_yolo_crops,
            root,
            request.conversation_id,
            request.run_id,
            [assignment.model_dump() for assignment in request.assignments],
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (ImportError, RuntimeError, OSError) as error:
        logger.warning("Could not process confirmed crops: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.post("/medicine-workflow/cancel")
async def cancel_medicine_workflow(
    request: CancelConfirmationRequest,
) -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    try:
        return await run_in_threadpool(
            cancel_confirmation,
            root,
            request.conversation_id,
            request.run_id,
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.post("/medicine-workflow/confirm-matches")
async def confirm_medicine_matches_route(
    request: ConfirmMedicineMatchesRequest,
) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    try:
        return await run_in_threadpool(
            confirm_medicine_matches,
            root,
            request.conversation_id,
            request.run_id,
            [choice.model_dump() for choice in request.choices],
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (ImportError, RuntimeError, OSError) as error:
        logger.warning("Could not complete medicine confirmation: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/predict", response_model=PredictionResponse)
async def predict(image: UploadFile = File(...)) -> PredictionResponse:
    import cv2
    import numpy as np

    from app.services.detection import YoloDetector

    content = await image.read()
    decoded = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")

    image_id = uuid4().hex
    detections = YoloDetector(Path("models/yolo/best.pt")).detect(decoded, image_id)
    return PredictionResponse(image_id=image_id, detections=detections)


@router.post("/rag/predict", response_model=PillRagResponse)
async def predict_pill_crop(image: UploadFile = File(...)) -> PillRagResponse:
    """Run RAG on one image crop produced by an upstream detector."""
    import cv2
    import numpy as np

    from app.services.pill_rag import PillRagService

    content = await image.read()
    decoded = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")

    try:
        service = PillRagService.from_paths(
            index_path=Path("data/pill_index/pills.index"),
            metadata_path=Path("data/pill_index/pills.json"),
            knowledge_path=Path("data/medicine_knowledge/medicines.json"),
        )
        result = service.search(decoded)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    candidates = []
    for candidate in result.candidates:
        knowledge = candidate.knowledge
        candidates.append(
            RagCandidateResponse(
                medicine_id=candidate.medicine_id,
                medicine_name=candidate.medicine_name,
                similarity=candidate.similarity,
                average_similarity=candidate.average_similarity,
                matched_image_count=candidate.matched_image_count,
                source_document_ids=list(candidate.source_document_ids),
                knowledge=(
                    RagKnowledgeResponse(
                        active_ingredient=knowledge.active_ingredient,
                        strength=knowledge.strength,
                        indication=knowledge.indication,
                        warning=knowledge.warning,
                        source_document_id=knowledge.source_document_id,
                        source_url=knowledge.source_url,
                        source_note=knowledge.source_note,
                    )
                    if knowledge is not None
                    else None
                ),
            )
        )
    return PillRagResponse(
        status=result.status,
        threshold=result.threshold,
        answer=result.answer,
        candidates=candidates,
    )


@router.post("/text-rag/query", response_model=TextRagResponse)
async def text_rag_query(request: TextRagRequest) -> TextRagResponse:
    try:
        answer, medicine_name, source = _text_rag_service().answer(request.question)
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return TextRagResponse(
        answer=answer,
        medicine_name=medicine_name or None,
        source=source or None,
    )


@router.post("/full-rag/predict", response_model=FullRagResponse)
async def full_rag_predict(
    question: str = Form(...),
    image: UploadFile = File(...),
) -> FullRagResponse:
    import cv2
    import numpy as np

    content = await image.read()
    decoded = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")
    try:
        from app.services.pill_rag import PillRagService

        image_result = PillRagService.from_paths(
            index_path=Path("data/pill_index/pills.index"),
            metadata_path=Path("data/pill_index/pills.json"),
            knowledge_path=Path("data/medicine_knowledge/medicines.json"),
        ).search(decoded)
        candidate = image_result.candidates[0] if image_result.candidates else None
        answer, medicine_name, source = _text_rag_service().answer(
            question, candidate.medicine_name if candidate else None
        )
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return FullRagResponse(
        answer=answer,
        medicine_name=medicine_name or (candidate.medicine_name if candidate else None),
        source=source or None,
        image_status=image_result.status,
        image_similarity=candidate.similarity if candidate else None,
    )


@router.post("/gemini/vision", response_model=GeminiVisionResponse)
async def gemini_vision(
    question: str = Form(...),
    image: UploadFile = File(...),
    history: str = Form("[]"),
) -> GeminiVisionResponse:
    from app.services.gemini_vision import GeminiVisionService

    content = await image.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(content) > MAX_GEMINI_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image must be smaller than 10 MB.")
    if image.content_type and not image.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Uploaded file must be an image.")
    try:
        parsed_history = json.loads(history)
        if not isinstance(parsed_history, list):
            raise ValueError("history must be a JSON array.")
        service = GeminiVisionService()
        answer = service.analyze_image(
            content,
            image.content_type or "application/octet-stream",
            question,
            parsed_history,
        )
    except (RuntimeError, ValueError, json.JSONDecodeError) as error:
        logger.warning("Gemini vision request failed: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:  # noqa: BLE001 - never leak an opaque 500
        logger.exception("Unexpected Gemini vision failure")
        raise HTTPException(
            status_code=503,
            detail=f"Gemini vision failed: {type(error).__name__}: {error}",
        ) from error
    return GeminiVisionResponse(answer=answer, model=service.model)


@router.post("/rag-chat", response_model=GeminiVisionResponse)
async def rag_chat(
    question: str = Form(...),
    image: UploadFile = File(...),
    history: str = Form("[]"),
) -> GeminiVisionResponse:
    """Run the local vision/text RAG pipeline, then let an LLM phrase its result."""
    import cv2
    import numpy as np

    content = await image.read()
    decoded = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")
    try:
        parsed_history = json.loads(history)
        if not isinstance(parsed_history, list):
            raise ValueError("history must be a JSON array.")

        from app.services.gemini_vision import GeminiVisionService

        root = Path(__file__).resolve().parents[2]
        results = _local_image_results(decoded, root)
        selected, graph_warnings = _select_local_predictions(results)
        text_sections = []
        text_sources = []
        for candidate in selected:
            if candidate is None:
                continue
            text_answer, _, text_source = _text_rag_service().answer(
                question, candidate.medicine_name
            )
            text_sections.append(f"{candidate.medicine_name}:\n{text_answer}")
            if text_source:
                text_sources.append(text_source)
        medicine_name = selected[0].medicine_name if selected and selected[0] else None
        context = (
            f"YOLO detections: {len(results)} vùng thuốc.\n"
            "Image RAG top-3 và lựa chọn sau Graph RAG:\n"
            + "\n".join(
                str(_prediction_payload(index, result, selected[index]))
                for index, (_, result) in enumerate(results)
            )
            + "\nText RAG results:\n"
            + "\n".join(text_sections)
            + "\nGraph warnings:\n"
            + "\n".join(graph_warnings or ["Không có cảnh báo."])
        )
        service = GeminiVisionService()
        answer = service.generate_from_context(question, context, parsed_history)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        logger.warning("Local RAG chat failed: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error
    return GeminiVisionResponse(answer=answer, model=service.model)


@router.post("/local-rag-chat", response_model=FullRagResponse)
async def local_rag_chat(
    question: str = Form(...),
    image: UploadFile | None = File(None),
) -> FullRagResponse:
    """Run YOLO, Image RAG, and Text RAG without an LLM."""
    import cv2
    import numpy as np

    if image is None:
        try:
            answer, medicine_name, source = _text_rag_service().answer(question)
            graph_context = _graph_rag_context(medicine_name)
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        return FullRagResponse(
            answer=f"[Text RAG]\n{answer}\n\n[Graph RAG]\n{graph_context}",
            medicine_name=medicine_name or None,
            source=source or None,
            image_status="not_run",
            image_similarity=None,
        )

    content = await image.read()
    decoded = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")
    try:
        root = Path(__file__).resolve().parents[2]
        results = _local_image_results(decoded, root)
        selected, graph_warnings = _select_local_predictions(results)
        text_sections = []
        text_sources = []
        for candidate in selected:
            if candidate is None:
                continue
            text_answer, _, text_source = _text_rag_service().answer(
                question, candidate.medicine_name
            )
            text_sections.append(f"{candidate.medicine_name}:\n{text_answer}")
            if text_source:
                text_sources.append(text_source)
        names = [candidate.medicine_name for candidate in selected if candidate]
        answer = (
            "[Image RAG - top-3 từng vùng]\n"
            + "\n".join(
                str(_prediction_payload(index, result, selected[index]))
                for index, (_, result) in enumerate(results)
            )
            + "\n\n[Text RAG - từng thuốc]\n"
            + "\n\n".join(text_sections)
            + "\n\n[Graph RAG]\n"
            + "\n".join(graph_warnings or ["Không có cảnh báo."])
        )
        medicine_name = names[0] if names else None
        text_medicine = medicine_name
        source = text_sources[0] if text_sources else None
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        logger.warning("Local RAG chat failed: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error
    candidate = selected[0] if selected and selected[0] else None
    return FullRagResponse(
        answer=answer,
        medicine_name=text_medicine or medicine_name,
        source=source or None,
        image_status="match" if candidate else "unknown",
        image_similarity=candidate.similarity if candidate else None,
        predictions=[
            _prediction_payload(index, result, selected[index])
            for index, (_, result) in enumerate(results)
        ],
        graph_warnings=graph_warnings,
    )


@router.post("/medicine-pipeline", response_model=FullRagResponse)
async def medicine_pipeline(
    question: str = Form(...),
    image: UploadFile = File(...),
) -> FullRagResponse:
    """YOLO -> type CNN -> OCR/Image RAG -> Graph RAG -> Text RAG."""
    import cv2
    import numpy as np

    content = await image.read()
    decoded = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")
    try:
        from app.services.medicine_pipeline import MedicinePipeline

        root = Path(__file__).resolve().parents[2]
        objects = MedicinePipeline.from_root(root).run(decoded, uuid4().hex)
        names: list[str] = []
        lines: list[str] = []
        predictions: list[dict[str, object]] = []
        for index, item in enumerate(objects, 1):
            classification = item.detection.classification
            if classification is None:
                continue
            if classification.label in {"hop", "vi"}:
                name = classification.ocr_text or "chưa đọc được tên thuốc"
                lines.append(
                    f"Đối tượng {index} ({classification.label}) - OCR dự đoán: {name}"
                )
                predictions.append({
                    "object": index,
                    "type": classification.label,
                    "ocr_text": classification.ocr_text,
                    "confidence": classification.confidence,
                })
            else:
                candidates = item.image_rag.candidates if item.image_rag else ()
                name = candidates[0].medicine_name if candidates else "chưa xác định"
                lines.append(
                    f"Đối tượng {index} (vien) - Image RAG dự đoán: {name}; "
                    f"top-3: {', '.join(candidate.medicine_name for candidate in candidates)}"
                )
                predictions.append({
                    "object": index,
                    "type": classification.label,
                    "medicine_name": name,
                    "top_k": [
                        {"medicine_name": c.medicine_name, "similarity": c.similarity}
                        for c in candidates
                    ],
                    "confidence": classification.confidence,
                })
            if name != "chưa xác định" and name != "chưa đọc được tên thuốc":
                names.append(name)

        graph = _graph_rag_context(", ".join(names))
        text_sections = []
        for name in names:
            text_answer, _, _ = _text_rag_service().answer(question, name)
            text_sections.append(f"{name}:\n{text_answer}")
        answer = (
            "KẾT QUẢ DỰ ĐOÁN (không khẳng định)\n"
            + "\n".join(lines)
            + "\n\nGRAPH RAG:\n"
            + graph
            + "\n\nTEXT RAG - từng thuốc:\n"
            + "\n\n".join(text_sections)
        )
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        logger.warning("Medicine pipeline failed: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error
    return FullRagResponse(
        answer=answer,
        medicine_name=names[0] if names else None,
        source=None,
        image_status="match" if names else "unknown",
        image_similarity=None,
        predictions=predictions,
    )


@router.post("/speech-to-text")
async def speech_to_text(audio: UploadFile = File(...)) -> dict[str, str]:
    if audio.content_type not in {"audio/wav", "audio/x-wav"}:
        raise HTTPException(
            status_code=415,
            detail="Hãy gửi bản ghi âm định dạng WAV.",
        )

    content = await audio.read(MAX_SPEECH_AUDIO_BYTES + 1)
    if not content:
        raise HTTPException(status_code=422, detail="Bản ghi âm đang trống.")
    if len(content) > MAX_SPEECH_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Bản ghi âm vượt quá dung lượng cho phép.")

    from app.services.speech_to_text import transcribe_audio

    try:
        text = await run_in_threadpool(transcribe_audio, content)
    except ImportError as error:
        logger.warning("Speech-to-text dependencies are unavailable: %s", error)
        raise HTTPException(
            status_code=503,
            detail='Tính năng giọng nói chưa được cài đặt. Chạy: pip install -e ".[speech-to-text]"',
        ) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except (OSError, RuntimeError) as error:
        logger.exception("Could not run Gipformer speech recognition")
        raise HTTPException(
            status_code=503,
            detail=f"Không thể tải hoặc chạy Gipformer 1.5: {error}",
        ) from error

    if not text:
        raise HTTPException(
            status_code=422,
            detail="Mình chưa nghe rõ lời nói. Hãy thử ghi âm lại nhé.",
        )
    return {"text": text}


@router.post("/medicine-chat", response_model=FullRagResponse)
async def medicine_chat(
    question: str = Form(...),
    image: UploadFile | None = File(None),
    history: str = Form("[]"),
    medicine_candidates: str = Form("[]"),
    conversation_id: str = Form(""),
) -> FullRagResponse:
    """Answer text-only or image-assisted medicine questions conversationally."""
    question = question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be empty.")
    parsed_history = _parse_chat_history(history)
    parsed_medicine_candidates = _parse_medicine_candidates(medicine_candidates)
    root = Path(__file__).resolve().parents[2]
    if not conversation_id:
        conversation_id = uuid4().hex
    if not re.fullmatch(r"[0-9a-f]{32}", conversation_id):
        raise HTTPException(status_code=422, detail="Invalid conversation id.")
    if image is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                "Ảnh thuốc phải đi qua xác nhận crop và ảnh mẫu trước khi tra cứu."
            ),
        )
    pending_stage = pending_confirmation_stage(root, conversation_id)
    if pending_stage:
        raise HTTPException(
            status_code=409,
            detail=(
                "Hoàn tất bước xác nhận đang chờ trước khi gửi tin nhắn tiếp theo."
            ),
        )
    workflow = WorkflowRunArtifacts(root, conversation_id)
    workflow.write_json(
        "input/request.json",
        {
            "question": question,
            "history": parsed_history,
            "has_image": image is not None,
            "conversation_medicine_candidates": parsed_medicine_candidates,
        },
    )
    workflow.add_step(
        "chat_input",
        "Câu hỏi và ngữ cảnh",
        "completed",
        "Đã lưu nội dung lượt chat để đối chiếu kết quả.",
        [workflow.artifact("input/request.json", "Xem nội dung đầu vào")],
    )
    intent_name = None
    packaging_follow_up = (
        image is None
        and bool(parsed_medicine_candidates)
        and _is_packaging_question(question)
    )
    source_follow_up = image is None and _is_source_question(question)
    candidate_follow_up = (
        image is None
        and (
            (
                bool(parsed_medicine_candidates)
                and _is_medicine_candidate_follow_up(question, parsed_history)
            )
            or source_follow_up
        )
    )
    citation_follow_up = source_follow_up
    routing_source = "semantic_router"
    if image is None:
        try:
            decision = await run_in_threadpool(classify_intent, question)
        except IntentRoutingError as error:
            logger.warning("Semantic intent routing failed: %s", error)
            workflow.add_step(
                "intent_routing",
                "Xác định nội dung cần hỗ trợ",
                "error",
                str(error),
            )
            raise HTTPException(
                status_code=503,
                detail={
                    "message": str(error),
                    "workflow_run": workflow.response_data(),
                },
            ) from error

        selected_intent = (
            decision.name if decision.name in INTENT_LABELS else None
        )
        if (
            selected_intent == "medicine_list"
            and _is_medicine_name_recall_question(question)
        ):
            selected_intent = "medicine_lookup"
            routing_source = "medicine_name_recall"
        elif (
            selected_intent in (None, "general_chat")
            and _is_explicit_medicine_list_question(question)
        ):
            selected_intent = "medicine_list"
            routing_source = "explicit_medicine_list_request"
        elif (
            source_follow_up
            and selected_intent in (
                None,
                "greeting",
                "general_chat",
                "medicine_list",
            )
        ):
            selected_intent = "medicine_lookup"
            routing_source = "source_follow_up"
        elif (
            (packaging_follow_up or candidate_follow_up)
            and selected_intent in (None, "general_chat", "medicine_list")
        ):
            selected_intent = "medicine_lookup"
            routing_source = "previous_image_candidates"
        intent_name = selected_intent or "general_chat"
        workflow.write_json(
            "intent_routing/results.json",
            {
                "intent": selected_intent,
                "confidence": decision.confidence,
                "fallback": selected_intent is None,
                "routing_source": routing_source,
            },
        )
        if not selected_intent:
            routing_summary = (
                "Chưa đủ chắc chắn để tra cứu thuốc; xử lý như trò chuyện thông thường."
            )
        elif packaging_follow_up:
            routing_summary = (
                "Đang tra cứu bao bì của các thuốc đã nhận diện trong ảnh trước."
            )
        elif routing_source == "explicit_medicine_list_request":
            routing_summary = "Đang tra cứu công dụng trong dữ liệu thuốc hiện có."
        elif routing_source == "previous_image_candidates":
            routing_summary = (
                "Đang tiếp tục tra cứu thuốc đã nhận diện từ ảnh trước."
            )
        else:
            routing_summary = (
                f"Đã nhận diện yêu cầu: {INTENT_LABELS[selected_intent]}."
            )
        workflow.add_step(
            "intent_routing",
            "Xác định nội dung cần hỗ trợ",
            "completed" if selected_intent else "warning",
            routing_summary,
            [workflow.artifact(
                "intent_routing/results.json",
                "Xem kết quả phân loại",
            )],
        )

    if image is None and intent_name == "greeting":
        answer = (
            "Chào bạn! 👋\n\n"
            "Mình là **Trợ lý thông tin thuốc của Medicine AI**. "
            "Mình có thể giúp tra cứu công dụng, cách dùng, lưu ý và "
            "thông tin tương tác thuốc có trong dữ liệu hiện có.\n\n"
            "Bạn có thể gửi **tên thuốc** hoặc **ảnh hộp, vỉ hay viên thuốc** "
            "để bắt đầu. Thông tin chỉ mang tính tham khảo, không thay thế "
            "tư vấn của bác sĩ hoặc dược sĩ."
        )
        workflow.write_json(
            "assistant/answer.json",
            {"model": "Medicine AI", "answer": answer},
        )
        workflow.add_step(
            "assistant",
            "Trả lời",
            "completed",
            "Đã phản hồi lời chào.",
            [workflow.artifact("assistant/answer.json", "Xem nội dung trả lời")],
        )
        return FullRagResponse(
            answer=answer,
            medicine_name=None,
            source=None,
            image_status="not_run",
            workflow_run=workflow.response_data(),
        )

    if image is None and intent_name == "medicine_list":
        try:
            matches = _text_rag_service().find_medicines_by_indication(question)
        except (FileNotFoundError, ImportError, ValueError, RuntimeError) as error:
            logger.warning("Local indication lookup failed: %s", error)
            workflow.add_step(
                "local_indication_search",
                "Tra cứu thuốc theo công dụng",
                "error",
                str(error),
            )
            raise HTTPException(
                status_code=503,
                detail={
                    "message": str(error),
                    "workflow_run": workflow.response_data(),
                },
            ) from error

        results = [
            {
                "medicine_name": chunk.medicine_name,
                "indication": chunk.text,
                "source": chunk.source,
            }
            for chunk in matches
        ]
        if matches:
            medicine_lines = "\n".join(
                f"- **{chunk.medicine_name}** — {chunk.text}"
                for chunk in matches
            )
            answer = (
                "Trong dữ liệu thuốc hiện có, các thuốc có thông tin ghi rõ "
                "liên quan đến nội dung bạn hỏi gồm:\n\n"
                f"{medicine_lines}\n\n"
                "Đây là thông tin tra cứu, không phải khuyến nghị tự dùng. "
                "Chỉ từ triệu chứng thì chưa thể xác định thuốc nào phù hợp "
                "với bạn; hãy hỏi bác sĩ hoặc dược sĩ."
            )
            summary = f"Tìm thấy {len(matches)} thuốc trong phần công dụng."
            status = "completed"
        else:
            answer = (
                "Mình chưa tìm thấy thông tin công dụng khớp với nội dung bạn "
                "hỏi trong dữ liệu thuốc hiện có, nên chưa thể liệt kê thuốc "
                "một cách đáng tin cậy. Bạn có thể cho mình biết tên thuốc "
                "cụ thể để tra cứu thông tin của thuốc đó."
            )
            summary = "Không tìm thấy thuốc có công dụng khớp trong dữ liệu."
            status = "warning"

        workflow.write_json(
            "indication_search/results.json",
            {
                "question": question,
                "matched_medicines": results,
            },
        )
        workflow.add_step(
            "local_indication_search",
            "Tra cứu thuốc theo công dụng",
            status,
            summary,
            [workflow.artifact(
                "indication_search/results.json",
                "Xem các kết quả phù hợp",
            )],
        )
        workflow.write_json(
            "assistant/answer.json",
            {"model": "Medicine AI", "answer": answer},
        )
        workflow.add_step(
            "assistant",
            "Trả lời",
            "completed",
            "Đã trình bày các kết quả có ghi nhận trong dữ liệu.",
            [workflow.artifact(
                "assistant/answer.json",
                "Xem nội dung trả lời",
            )],
        )
        return FullRagResponse(
            answer=answer,
            medicine_name=None,
            source=None,
            image_status="not_run",
            workflow_run=workflow.response_data(),
        )

    if image is None and intent_name == "general_chat":
        try:
            from app.services.deepseek_chat import DeepSeekChatService

            service = DeepSeekChatService()
            answer = service.generate_general_response(question, parsed_history)
        except (ImportError, ValueError, RuntimeError) as error:
            logger.warning("General chat failed: %s", error)
            workflow.add_step(
                "assistant",
                "Trả lời",
                "error",
                str(error),
            )
            raise HTTPException(
                status_code=503,
                detail={
                    "message": str(error),
                    "workflow_run": workflow.response_data(),
                },
            ) from error

        workflow.write_json(
            "assistant/answer.json",
            {"model": service.model, "answer": answer},
        )
        workflow.add_step(
            "assistant",
            "Trả lời",
            "completed",
            f"Được tạo bởi {service.model}.",
            [workflow.artifact("assistant/answer.json", "Xem nội dung trả lời")],
        )
        return FullRagResponse(
            answer=answer,
            medicine_name=None,
            source=None,
            image_status="not_run",
            workflow_run=workflow.response_data(),
        )

    try:
        from app.services.deepseek_chat import DeepSeekChatService

        graph = _graph_rag_service(root)
        text_rag = None
        text_rag_outputs: list[dict[str, str | None]] = []
        assistant_display_names: dict[str, str] = {}
        predictions: list[dict[str, object]] = []
        assistant_predictions: list[dict[str, object]] = []
        candidate_groups: list[list[dict[str, object]]] = []
        candidate_combinations: list[dict[str, object]] = []
        graph_warnings: list[str] = []
        text_sections: list[str] = []
        sources: list[str] = []
        medicine_names: list[str] = []
        image_status = "not_run"
        image_match_found = False
        conversation_candidates_used = False

        if image is not None:
            if image.content_type and not image.content_type.startswith("image/"):
                raise HTTPException(status_code=415, detail="Uploaded file is not an image.")
            content = await image.read(MAX_GEMINI_IMAGE_BYTES + 1)
            if len(content) > MAX_GEMINI_IMAGE_BYTES:
                raise HTTPException(status_code=413, detail="Image exceeds 10 MB.")
            if not content:
                raise HTTPException(status_code=400, detail="Uploaded image is empty.")

            import cv2
            import numpy as np

            decoded = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
            if decoded is None:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded file is not a valid image.",
                )

            from app.services.medicine_pipeline import MedicinePipeline

            objects = MedicinePipeline.from_root(root).run(
                decoded,
                workflow.run_id,
                workflow=workflow,
            )
            for index, item in enumerate(objects, 1):
                classification = item.detection.classification
                if classification is None:
                    graph_warnings.append(
                        f"Đối tượng {index}: chưa phân loại được hộp, vỉ hoặc viên."
                    )
                    prediction = {"object": index, "type": None, "top_k": []}
                    predictions.append(prediction)
                    assistant_predictions.append(prediction)
                    continue

                if classification.label in {"hop", "vi"}:
                    ocr_text = item.ocr_text or classification.ocr_text
                    candidates = []
                    if ocr_text:
                        image_match_found = True
                        candidates.append({
                            "medicine_name": ocr_text,
                            "source": "ocr",
                            "similarity": None,
                        })
                        candidate_groups.append(candidates)
                    else:
                        graph_warnings.append(
                            f"Đối tượng {index}: OCR chưa đọc được tên thuốc."
                        )
                    prediction = {
                        "object": index,
                        "type": classification.label,
                        "ocr_text": ocr_text,
                        "confidence": classification.confidence,
                        "top_k": candidates,
                    }
                    predictions.append(prediction)
                    assistant_predictions.append(prediction)
                    continue

                if classification.label == "vien":
                    image_result = item.image_rag
                    image_candidates = image_result.candidates[:3] if image_result else ()
                    threshold = image_result.threshold if image_result else 1.0
                    eligible_candidates = [
                        candidate
                        for candidate in image_candidates
                        if candidate.similarity >= threshold
                    ]
                    candidates = [
                        {
                            "medicine_name": candidate.medicine_name,
                            "source": "image-rag",
                            "similarity": candidate.similarity,
                        }
                        for candidate in image_candidates
                    ]
                    if eligible_candidates:
                        candidate_groups.append([
                            {
                                "medicine_name": candidate.medicine_name,
                                "source": "image-rag",
                                "similarity": candidate.similarity,
                            }
                            for candidate in eligible_candidates
                        ])
                        if image_result and image_result.status == "match":
                            image_match_found = True
                        if len(eligible_candidates) < len(image_candidates):
                            graph_warnings.append(
                                f"Đối tượng {index}: một số ứng viên phụ dưới ngưỡng "
                                "tương đồng bị loại; ứng viên đạt ngưỡng vẫn được giữ "
                                "để đối chiếu."
                            )
                    else:
                        if candidates:
                            graph_warnings.append(
                                f"Đối tượng {index}: độ tương đồng dưới ngưỡng; "
                                "ứng viên chỉ lưu để người dùng xem lại."
                            )
                        else:
                            graph_warnings.append(
                                f"Đối tượng {index}: Image RAG chưa tìm được ứng viên."
                            )
                    predictions.append({
                        "object": index,
                        "type": classification.label,
                        "confidence": classification.confidence,
                        "top_k": candidates,
                    })
                    assistant_predictions.append({
                        "object": index,
                        "type": classification.label,
                        "confidence": classification.confidence,
                        "threshold": threshold,
                        "top_k": [
                            {
                                "medicine_name": candidate.medicine_name,
                                "similarity": candidate.similarity,
                            }
                            for candidate in eligible_candidates
                        ],
                    })
                    continue

                graph_warnings.append(
                    f"Đối tượng {index}: nhãn phân loại không được hỗ trợ "
                    f"({classification.label})."
                )
                prediction = {
                    "object": index,
                    "type": classification.label,
                    "top_k": [],
                }
                predictions.append(prediction)
                assistant_predictions.append(prediction)

            candidate_combinations, combinations_truncated = (
                _rank_medicine_combinations(candidate_groups, graph)
            )
            known_conflict_warnings = _known_conflicts_between_groups(
                candidate_groups,
                graph,
            )
            graph_warnings.extend(known_conflict_warnings)
            if combinations_truncated:
                graph_warnings.append(
                    "Có quá nhiều tổ hợp ứng viên; chỉ 5.000 tổ hợp đầu được chấm điểm."
                )
            if not candidate_combinations and objects:
                if known_conflict_warnings and all(candidate_groups):
                    graph_warnings.append(
                        "Trong các tổ hợp đã xét, các tổ hợp có thuốc được ghi nhận "
                        "là có thể ảnh hưởng lẫn nhau đã bị loại; không còn tổ hợp "
                        "phù hợp để tra cứu chung."
                    )
                else:
                    graph_warnings.append(
                        "Chưa có tên thuốc đủ rõ để tạo tổ hợp ứng viên."
                    )

            for combination in candidate_combinations:
                names = combination["medicine_names"]
                if isinstance(names, list):
                    for name in names:
                        if isinstance(name, str) and name not in medicine_names:
                            medicine_names.append(name)

            if medicine_names:
                text_rag = _text_rag_service()
                for name in medicine_names:
                    text_answer, matched_medicine_name, source = text_rag.answer(
                        question,
                        name,
                    )
                    if matched_medicine_name and (
                        source or matched_medicine_name != name
                    ):
                        assistant_display_names[name] = matched_medicine_name
                    text_rag_outputs.append({
                        "medicine_name": name,
                        "answer": text_answer,
                        "source": source or None,
                    })
                    text_section = f"{name}:\n{text_answer}"
                    if source:
                        text_section += f"\nNguồn: {source}"
                    text_sections.append(text_section)
                    if source:
                        sources.append(source)
            graph_context = graph.context_for([
                assistant_display_names.get(name, name)
                for name in medicine_names
            ])
            image_status = "match" if image_match_found else "unknown"
        else:
            medicine_names = graph.mentioned_medicines(question)
            if not medicine_names and source_follow_up:
                text_rag = _text_rag_service()
                medicine_names = text_rag.find_medicines_mentioned(question)
            history_text = "\n".join(
                part["text"]
                for message in parsed_history
                if message["role"] == "user"
                for part in message["parts"]
            )
            if not medicine_names:
                medicine_names = graph.mentioned_medicines(history_text)
            if not medicine_names and source_follow_up:
                previous_names = _previous_assistant_medicine_names(parsed_history)
                if previous_names:
                    text_rag = _text_rag_service()
                    medicine_names = text_rag.find_medicines_mentioned(
                        "\n".join(previous_names)
                    )
            if not medicine_names:
                persisted_candidates = previous_image_candidates(
                    root,
                    conversation_id,
                )
                if persisted_candidates is not None:
                    parsed_medicine_candidates = persisted_candidates
                if parsed_medicine_candidates:
                    medicine_names = parsed_medicine_candidates
                    conversation_candidates_used = True
            if not medicine_names:
                name_hint = _medicine_name_hint(question)
                name_suggestions = (
                    _text_rag_service().find_medicines_by_name_fragment(name_hint)
                    if name_hint
                    else []
                )
                if name_suggestions:
                    answer = (
                        f"Mình chưa xác định được thuốc chỉ từ phần tên "
                        f"“{name_hint}”. Một số tên gần giống trong dữ liệu là: "
                        f"{', '.join(name_suggestions)}. Bạn nhận ra tên nào không? "
                        "Nếu chưa chắc, hãy gửi ảnh hộp hoặc vỉ thuốc."
                    )
                else:
                    answer = (
                        "Mình chưa nhận ra tên thuốc cụ thể trong câu hỏi nên chưa "
                        "thể tra cứu chính xác. Bạn muốn hỏi về thuốc nào? Hãy gửi "
                        "tên thuốc hoặc ảnh hộp, vỉ để mình kiểm tra đúng loại nhé."
                    )
                workflow.write_json(
                    "medicine_lookup/results.json",
                    {
                        "matched_medicines": [],
                        "candidate_medicines": name_suggestions,
                        "source": (
                            "partial_name_hint"
                            if name_suggestions
                            else "not_found"
                        ),
                    },
                )
                workflow.add_step(
                    "medicine_lookup",
                    "Tìm tên thuốc trong câu hỏi",
                    "warning",
                    (
                        "Có nhiều tên thuốc gần giống; cần người dùng xác nhận."
                        if name_suggestions
                        else "Chưa tìm thấy tên thuốc cụ thể; chưa tra cứu thuốc để tránh nhầm kết quả."
                    ),
                    [workflow.artifact(
                        "medicine_lookup/results.json",
                        "Xem kết quả nhận diện tên thuốc",
                    )],
                )
                workflow.write_json(
                    "assistant/answer.json",
                    {"model": "Medicine AI", "answer": answer},
                )
                workflow.add_step(
                    "assistant",
                    "Trả lời",
                    "completed",
                    "Đã hỏi lại tên thuốc cần tra cứu.",
                    [workflow.artifact(
                        "assistant/answer.json",
                        "Xem nội dung trả lời",
                    )],
                )
                return FullRagResponse(
                    answer=answer,
                    medicine_name=None,
                    source=None,
                    image_status="not_run",
                    workflow_run=workflow.response_data(),
                )

            workflow.write_json(
                "medicine_lookup/results.json",
                {
                    "matched_medicines": medicine_names,
                    "source": (
                        "previous_image_candidates"
                        if conversation_candidates_used
                        else "question_or_user_history"
                    ),
                },
            )
            workflow.add_step(
                "medicine_lookup",
                "Tìm tên thuốc trong câu hỏi và cuộc trò chuyện",
                "completed",
                (
                    "Đang tiếp tục tra cứu các ứng viên từ ảnh đã gửi trước đó."
                    if conversation_candidates_used
                    else f"Đã tìm thấy {len(medicine_names)} thuốc cần tra cứu."
                ),
                [workflow.artifact(
                    "medicine_lookup/results.json",
                    "Xem tên thuốc được dùng để tra cứu",
                )],
            )
            text_rag = _text_rag_service()
            for name in medicine_names[:10]:
                text_answer, matched_medicine_name, source = text_rag.answer(
                    question,
                    name,
                )
                if matched_medicine_name and (
                    source or matched_medicine_name != name
                ):
                    assistant_display_names[name] = matched_medicine_name
                text_rag_outputs.append({
                    "medicine_name": name,
                    "answer": text_answer,
                    "source": source or None,
                })
                text_section = f"{name}:\n{text_answer}"
                if source:
                    text_section += f"\nNguồn: {source}"
                text_sections.append(text_section)
                if source:
                    sources.append(source)
            graph_warnings.extend(
                _known_conflicts_between_groups(
                    [[{"medicine_name": name}] for name in medicine_names],
                    graph,
                )
            )
            graph_context = graph.context_for([
                assistant_display_names.get(name, name)
                for name in medicine_names
            ])

        if text_rag_outputs:
            workflow.write_json("text_search/results.json", text_rag_outputs)
            workflow.add_step(
                "text_search",
                "Text RAG — tra cứu thông tin thuốc",
                "completed",
                f"Đã truy vấn {len(text_rag_outputs)} thuốc trong kho Text RAG.",
                [workflow.artifact(
                    "text_search/results.json",
                    "Xem nội dung và nguồn tra cứu",
                )],
            )
        relation_results = {
            "medicine_names": medicine_names,
            "relations": graph_context,
            "warnings": graph_warnings,
            "candidate_combinations": candidate_combinations,
        }
        workflow.write_json("medicine_relations/results.json", relation_results)
        relation_status = (
            "warning"
            if graph_warnings or len(medicine_names) < 2
            else "completed"
        )
        if len(medicine_names) < 2:
            relation_summary = "Chưa đủ 2 thuốc để kiểm tra xung đột."
            if graph_warnings:
                relation_summary += " Có lưu ý cần xem lại."
        elif graph_warnings:
            relation_summary = "Có lưu ý cần xem lại."
        else:
            relation_summary = (
                f"Đã tra cứu quan hệ cho {len(medicine_names)} thuốc."
            )
        workflow.add_step(
            "medicine_relations",
            "Graph RAG — kiểm tra quan hệ/xung đột thuốc",
            relation_status,
            relation_summary,
            [workflow.artifact(
                "medicine_relations/results.json",
                "Xem chi tiết kết quả",
            )],
        )

        if citation_follow_up:
            citation_entries = []
            image_entries = []
            seen_citations: set[tuple[str, str]] = set()
            previous_names = _previous_assistant_medicine_names(parsed_history)
            citation_rag = text_rag or _text_rag_service()
            question_names = citation_rag.find_medicines_mentioned(question)
            citation_names = question_names or previous_names or medicine_names
            if citation_names:
                source_entries = []
                queried_names = set()
                for result in text_rag_outputs:
                    name = result["medicine_name"]
                    source = result["source"]
                    if not isinstance(name, str):
                        continue
                    queried_names.add(_normalize_follow_up_text(name))
                    if isinstance(source, str) and source:
                        source_entries.append((
                            assistant_display_names.get(name, name),
                            source,
                        ))
                for name in citation_names:
                    if _normalize_follow_up_text(name) in queried_names:
                        continue
                    _, matched_name, source = citation_rag.answer(question, name)
                    if matched_name and source:
                        source_entries.append((matched_name, source))
            else:
                previous_sources = previous_image_text_sources(
                    root,
                    conversation_id,
                )
                source_entries = list(previous_sources or [])
                for result in text_rag_outputs:
                    name = result["medicine_name"]
                    source = result["source"]
                    if not isinstance(name, str) or not isinstance(source, str):
                        continue
                    source_entries.append((
                        assistant_display_names.get(name, name),
                        source,
                    ))
            for display_name, source in source_entries:
                citation = (display_name, source)
                if citation not in seen_citations:
                    if _is_image_source(source):
                        image_entries.append(citation)
                    else:
                        citation_entries.append(citation)
                    seen_citations.add(citation)

            if citation_entries or image_entries:
                answer_sections = []
                if citation_entries:
                    citation_lines = "\n".join(
                        f"- **{name}** — {source}"
                        for name, source in citation_entries
                    )
                    answer_sections.append(
                        "Tài liệu tra cứu được:\n\n" + citation_lines
                    )
                if image_entries:
                    image_lines = "\n".join(
                        f"- **{name}** — {source}"
                        for name, source in image_entries
                    )
                    answer_sections.append(
                        "Chỉ có ảnh bao bì tham khảo cho các tên sau:\n\n"
                        + image_lines
                        + "\n\nẢnh chỉ giúp đối chiếu hình dạng hoặc bao bì, "
                        "không chứng minh công dụng hay cảnh báo của thuốc."
                    )
                if not citation_entries:
                    answer_sections.append(
                        "Mình chưa tìm thấy tài liệu hướng dẫn sử dụng để xác "
                        "nhận công dụng của các thuốc này."
                    )
                if previous_names:
                    answer_sections.append(
                        "Các tên nhận diện từ ảnh vẫn là ứng viên, chưa được "
                        "xác nhận là thuốc trong ảnh."
                    )
                answer_sections.append(
                    "Cảnh báo tương tác không có nguồn tài liệu riêng trong "
                    "kết quả này nên mình không thể trích dẫn như thông tin "
                    "đã được kiểm chứng."
                )
                answer = "\n\n".join(answer_sections)
                citation_status = "completed" if citation_entries else "warning"
                citation_summary = (
                    f"Đã tìm thấy tài liệu cho {len(citation_entries)} thuốc."
                    if citation_entries
                    else "Chỉ tìm thấy ảnh tham khảo, chưa có tài liệu xác nhận."
                )
            else:
                answer = (
                    "Mình chưa tìm thấy nguồn tài liệu được ghi kèm cho các "
                    "thuốc đã tra cứu trong dữ liệu hiện có."
                )
                citation_status = "warning"
                citation_summary = "Không tìm thấy nguồn tài liệu được ghi kèm."

            workflow.write_json(
                "assistant/answer.json",
                {"model": "Medicine AI", "answer": answer},
            )
            workflow.add_step(
                "assistant",
                "Trích dẫn nguồn tài liệu",
                citation_status,
                citation_summary,
                [workflow.artifact(
                    "assistant/answer.json",
                    "Xem nội dung trả lời",
                )],
            )
            distinct_sources = list(dict.fromkeys(
                source for _, source in citation_entries
            ))
            return FullRagResponse(
                answer=answer,
                medicine_name=(
                    citation_entries[0][0]
                    if len(citation_entries) == 1
                    else None
                ),
                source=(
                    distinct_sources[0]
                    if len(distinct_sources) == 1
                    else None
                ),
                image_status="not_run",
                workflow_run=workflow.response_data(),
            )

        eligible_image_candidates = []
        for prediction in assistant_predictions:
            threshold = prediction.get("threshold")
            raw_candidates = prediction.get("top_k")
            if not isinstance(threshold, (int, float)):
                continue
            if not isinstance(raw_candidates, list):
                continue

            matched_candidates = []
            for candidate in raw_candidates:
                if not isinstance(candidate, dict):
                    continue
                name = candidate.get("medicine_name")
                similarity = candidate.get("similarity")
                if not isinstance(name, str) or not isinstance(
                    similarity, (int, float)
                ):
                    continue
                if similarity < threshold:
                    continue
                matched_candidates.append({
                    "medicine_name": assistant_display_names.get(name, name),
                    "similarity": similarity,
                    "threshold": threshold,
                })
            if matched_candidates:
                eligible_image_candidates.append({
                    "object": prediction.get("object"),
                    "candidates": matched_candidates,
                })

        context_parts = [
            "Text RAG results:\n" + "\n\n".join(text_sections),
            graph_context,
        ]
        if eligible_image_candidates:
            context_parts.insert(
                0,
                "Image matches above threshold (unconfirmed candidates):\n"
                + json.dumps(eligible_image_candidates, ensure_ascii=False),
            )
        if predictions:
            context_parts.insert(
                0,
                "Medicine detections and per-object candidates:\n"
                + json.dumps(assistant_predictions, ensure_ascii=False),
            )
        if candidate_combinations:
            context_parts.append(
                "Top-3 candidate combinations ranked by Image RAG similarity "
                "and explicit support relations:\n"
                + json.dumps(candidate_combinations, ensure_ascii=False)
            )
        if conversation_candidates_used:
            context_parts.insert(
                0,
                "Medicines from the previous image are unconfirmed candidates: "
                + ", ".join(medicine_names),
            )
        if graph_warnings:
            context_parts.append(
                "Warnings (do not discard visually recognized candidates):\n"
                + "\n".join(graph_warnings)
            )
        if image is not None:
            for group in candidate_groups:
                for candidate in group:
                    name = candidate.get("medicine_name")
                    if (
                        candidate.get("source") == "image-rag"
                        and isinstance(name, str)
                    ):
                        assistant_display_names.setdefault(
                            name,
                            "ứng viên từ ảnh chưa được xác nhận",
                        )
        elif conversation_candidates_used:
            for name in medicine_names:
                assistant_display_names.setdefault(
                    name,
                    "ứng viên từ ảnh chưa được xác nhận",
                )
        context = "\n\n".join(context_parts)
        for dataset_name, display_name in assistant_display_names.items():
            if dataset_name != display_name:
                context = context.replace(dataset_name, display_name)
        service = DeepSeekChatService()
        additional_instruction = (
            "Do not diagnose from symptoms, prescribe medicine, or invent dosage "
            "advice. Treat names read from images or found by visual similarity as "
            "unconfirmed candidates. For image candidates, only mention candidates "
            "whose similarity meets the supplied threshold; do not present "
            "below-threshold candidates as possible identifications, and do not "
            "invent candidate names absent from the supplied results. Only mention "
            "medicine interactions when they "
            "are explicitly present in the supplied information, and explain that "
            "they have not been independently confirmed. Do not use technical terms "
            "or name internal tools, models, or file formats in the answer. A missing "
            "record does not prove that a medicine combination is safe. If relevant "
            "details are missing, ask one focused follow-up question and do not assume "
            "the user takes a candidate medicine. When local medicine lookup provides "
            "a display name, use that name instead of any internal dataset label. "
            "Keep medicine names concise: do not append dosage forms, package "
            "configurations, box/blister/tablet counts, or redundant phrases such as "
            "'(viên nhai)' unless the user explicitly asks about formulation or "
            "packaging."
        )
        if eligible_image_candidates:
            additional_instruction += (
                " When the context lists image matches above threshold, explicitly "
                "name them as possible but unconfirmed identifications. Do not say "
                "that all candidates are below threshold; warnings about excluded "
                "candidates apply only to the alternatives that did not meet it."
            )
        if conversation_candidates_used:
            additional_instruction += (
                " When a message has no medicine name but conversation medicine "
                "candidates are supplied, interpret it as a follow-up about those "
                "candidates; do not ask the user to repeat their names."
            )
        if packaging_follow_up:
            additional_instruction += (
                " For questions about package appearance or color, use only the "
                "supplied local packaging descriptions. Do not identify a medicine "
                "from color alone. If no description is available, say the package "
                "cannot be verified from the current data and ask for a clear photo "
                "of its printed name or active ingredient."
            )
        if source_follow_up:
            additional_instruction += (
                " When asked where information came from, cite only the exact "
                "source labels included after 'Nguồn:' in the supplied Text RAG "
                "results. Do not claim that no local lookup occurred when those "
                "results contain retrieved information."
            )

        def save_llm_request(payload: dict[str, Any]) -> None:
            workflow.write_json("assistant/llm_request.json", payload)

        answer = service.generate_from_context(
            question,
            context,
            parsed_history,
            additional_instruction=additional_instruction,
            on_request=save_llm_request,
        )
        workflow.add_step(
            "llm_request",
            "Nội dung gửi cho LLM",
            "completed",
            f"Đã lưu request gửi tới {service.model}.",
            [workflow.artifact(
                "assistant/llm_request.json",
                "Xem nội dung gửi cho LLM",
            )],
        )
        workflow.write_json(
            "assistant/answer.json",
            {"model": service.model, "answer": answer},
        )
        workflow.add_step(
            "assistant",
            "Câu trả lời cuối cùng",
            "completed",
            f"Được tạo bởi {service.model}.",
            [workflow.artifact("assistant/answer.json", "Xem nội dung trả lời")],
        )
    except (FileNotFoundError, ImportError, ValueError, RuntimeError) as error:
        logger.warning("Medicine chat failed: %s", error)
        workflow.add_step(
            "error",
            "Bước xử lý chưa hoàn tất",
            "error",
            str(error),
        )
        raise HTTPException(
            status_code=503,
            detail={
                "message": str(error),
                "workflow_run": workflow.response_data(),
            },
        ) from error

    return FullRagResponse(
        answer=answer,
        medicine_name=medicine_names[0] if medicine_names else None,
        source=sources[0] if sources else None,
        image_status=image_status,
        predictions=predictions,
        graph_warnings=graph_warnings,
        candidate_combinations=candidate_combinations,
        workflow_run=workflow.response_data(),
    )


@router.get(
    "/workflow-runs/{conversation_id}/{run_id}/files/{artifact_path:path}",
    include_in_schema=False,
)
def workflow_artifact(
    conversation_id: str,
    run_id: str,
    artifact_path: str,
) -> FileResponse:
    root = Path(__file__).resolve().parents[2]
    try:
        path = resolve_workflow_artifact(
            root,
            conversation_id,
            run_id,
            artifact_path,
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    import mimetypes

    media_type, _ = mimetypes.guess_type(path.name)
    return FileResponse(
        path,
        media_type=media_type or "application/octet-stream",
        headers={
            "Content-Disposition": "inline",
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.delete("/workflow-runs", include_in_schema=False)
def clear_workflow_outputs() -> dict[str, int]:
    root = Path(__file__).resolve().parents[2]
    return {"deleted_folders": clear_workflow_runs(root)}
