import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.services.workflow_artifacts import (
    WorkflowRunArtifacts,
    resolve_workflow_artifact,
)
from app.services.medicine_combinations import rank_medicine_combinations

PENDING_STAGES = {
    "awaiting_crop_confirmation",
    "awaiting_medicine_confirmation",
}


def _configured_path(root: Path, variable: str, relative_default: str) -> Path:
    value = Path(os.getenv(variable, str(root / relative_default)))
    return value if value.is_absolute() else root / value


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not read workflow image: {path}")
    return image


def _load_state(
    root: Path,
    conversation_id: str,
    run_id: str,
) -> tuple[WorkflowRunArtifacts, dict[str, Any]]:
    workflow = WorkflowRunArtifacts.resume(root, conversation_id, run_id)
    state_path = resolve_workflow_artifact(
        root,
        conversation_id,
        run_id,
        "confirmation/state.json",
    )
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise ValueError("Confirmation workflow state is invalid.")
    return workflow, state


def _write_state(
    workflow: WorkflowRunArtifacts,
    state: dict[str, Any],
    label: str,
    status: str,
    summary: str,
) -> None:
    workflow.write_json("confirmation/state.json", state)
    workflow.add_step(
        "confirmation",
        label,
        status,
        summary,
        [workflow.artifact("confirmation/state.json", "Xem trạng thái xác nhận")],
    )


def pending_confirmation_stage(
    root: Path,
    conversation_id: str,
) -> str | None:
    if len(conversation_id) != 32 or any(
        character not in "0123456789abcdef" for character in conversation_id
    ):
        return None
    conversation_directory = (
        root / "data" / "processed" / "workflow_runs" / conversation_id
    )
    if conversation_directory.is_symlink() or not conversation_directory.is_dir():
        return None
    for run_directory in sorted(
        conversation_directory.iterdir(),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    ):
        if run_directory.is_symlink() or not run_directory.is_dir():
            continue
        try:
            workflow, state = _load_state(
                root,
                conversation_id,
                run_directory.name,
            )
        except (FileNotFoundError, OSError, ValueError):
            continue
        if state.get("stage") in PENDING_STAGES:
            return str(state["stage"])
        if workflow.run_id == run_directory.name:
            return None
    return None


def cancel_confirmation(
    root: Path,
    conversation_id: str,
    run_id: str,
) -> dict[str, str]:
    workflow, state = _load_state(root, conversation_id, run_id)
    if state.get("stage") not in PENDING_STAGES:
        raise ValueError("Luồng xác nhận này không còn chờ xử lý.")

    state["stage"] = "cancelled"
    _write_state(
        workflow,
        state,
        "Đã thoát xác nhận ảnh",
        "warning",
        "Người dùng đã thoát khỏi quy trình xác nhận ảnh trước khi tra cứu.",
    )
    return {
        "stage": "cancelled",
        "conversation_id": conversation_id,
        "run_id": run_id,
    }


def start_yolo_confirmation(
    root: Path,
    conversation_id: str,
    question: str,
    history: list[dict[str, Any]],
    image_content: bytes,
) -> dict[str, Any]:
    decoded = cv2.imdecode(
        np.frombuffer(image_content, np.uint8),
        cv2.IMREAD_COLOR,
    )
    if decoded is None:
        raise ValueError("Uploaded file is not a valid image.")

    workflow = WorkflowRunArtifacts(root, conversation_id)
    workflow.write_json(
        "input/request.json",
        {
            "question": question,
            "history": history,
            "has_image": True,
            "confirmation_flow": True,
        },
    )
    workflow.add_step(
        "chat_input",
        "Câu hỏi và ngữ cảnh",
        "completed",
        "Đã lưu câu hỏi và ảnh để bắt đầu quy trình xác nhận.",
        [workflow.artifact("input/request.json", "Xem nội dung đầu vào")],
    )
    workflow.write_image("input/original.jpg", decoded)
    detector_path = _configured_path(root, "YOLO_MODEL_PATH", "models/yolo/best.pt")
    from app.services.detection import YoloDetector

    detector = YoloDetector(detector_path)
    detections = detector.detect(
        decoded,
        workflow.run_id,
        crop_directory=workflow.directory("yolo/crops"),
        annotated_image_path=workflow.directory("yolo") / "detections.jpg",
    )
    if not detections:
        workflow.add_step(
            "yolo",
            "Tìm các phần thuốc trong ảnh",
            "warning",
            "Không tìm thấy thuốc trong ảnh; hãy gửi ảnh khác rõ hơn.",
            [workflow.artifact("input/original.jpg", "Mở ảnh gốc")],
        )
        raise ValueError("Không tìm thấy thuốc trong ảnh. Hãy thử gửi ảnh rõ hơn.")

    crop_rows = []
    crop_artifacts = [
        workflow.artifact("input/original.jpg", "Mở ảnh gốc"),
        workflow.artifact("yolo/detections.jpg", "Mở ảnh đã đánh dấu"),
    ]
    for crop_id, detection in enumerate(detections, 1):
        if detection.crop_path is None:
            raise OSError("YOLO detected an object without saving its crop.")
        relative_path = f"yolo/crops/{Path(detection.crop_path).name}"
        crop_rows.append({
            "crop_id": crop_id,
            "label": detection.label,
            "confidence": detection.confidence,
            "bounding_box": detection.bounding_box,
            "crop": relative_path,
        })
        crop_artifacts.append(
            workflow.artifact(relative_path, f"Mở phần ảnh {crop_id}")
        )
    workflow.write_json("yolo/detections.json", crop_rows)
    crop_artifacts.append(
        workflow.artifact("yolo/detections.json", "Xem thông tin các phần ảnh")
    )
    workflow.add_step(
        "yolo",
        "Tìm các phần thuốc trong ảnh",
        "completed",
        f"Tìm thấy {len(crop_rows)} phần ảnh. Hãy xác nhận các phần thuốc trước khi tiếp tục.",
        crop_artifacts,
    )

    state = {
        "stage": "awaiting_crop_confirmation",
        "question": question,
        "history": history,
        "crops": crop_rows,
        "groups": [],
    }
    _write_state(
        workflow,
        state,
        "Chờ xác nhận các phần ảnh",
        "warning",
        "Cần xác nhận các phần ảnh trước khi tiếp tục tìm tên thuốc.",
    )
    return {
        "stage": state["stage"],
        "conversation_id": conversation_id,
        "run_id": workflow.run_id,
        "question": question,
        "message": (
            f"Mình tìm thấy {len(crop_rows)} phần ảnh. "
            "Hãy xếp các phần ảnh cùng thuốc vào một nhóm và bỏ chọn phần ảnh không phải thuốc."
        ),
        "crops": [
            {
                "crop_id": item["crop_id"],
                "confidence": item["confidence"],
                "url": workflow.artifact(item["crop"], f"Phần ảnh {item['crop_id']}")["url"],
            }
            for item in crop_rows
        ],
        "workflow_run": workflow.response_data(),
    }


def confirm_yolo_crops(
    root: Path,
    conversation_id: str,
    run_id: str,
    assignments: list[dict[str, Any]],
) -> dict[str, Any]:
    workflow, state = _load_state(root, conversation_id, run_id)
    if state.get("stage") != "awaiting_crop_confirmation":
        raise ValueError("Bước xác nhận ảnh này đã kết thúc.")

    crops = state.get("crops")
    if not isinstance(crops, list):
        raise ValueError("Danh sách phần ảnh không hợp lệ.")
    expected_ids = {item["crop_id"] for item in crops}
    assigned_ids = [item.get("crop_id") for item in assignments]
    if len(assigned_ids) != len(set(assigned_ids)) or set(assigned_ids) != expected_ids:
        raise ValueError("Hãy chọn một lựa chọn cho từng phần ảnh.")

    assignments_by_id = {item["crop_id"]: item["group_id"] for item in assignments}
    kept = [
        item for item in crops
        if assignments_by_id[item["crop_id"]] is not None
    ]
    if not kept:
        raise ValueError("Hãy chọn ít nhất một phần ảnh là thuốc để tiếp tục.")
    max_group_id = len(crops)
    if any(
        not isinstance(group_id, int) or group_id < 1 or group_id > max_group_id
        for group_id in assignments_by_id.values()
        if group_id is not None
    ):
        raise ValueError("Số nhóm phải nằm trong khoảng từ 1 đến số phần ảnh.")

    classifier_path = _configured_path(root, "TYPE_MODEL_PATH", "models/final_model.pt")
    from app.services.classification import MedicineTypeClassifier

    classifier = MedicineTypeClassifier(classifier_path)
    ocr = None
    classified_crops: list[dict[str, Any]] = []
    grouped_crops: dict[int, list[dict[str, Any]]] = {}
    for crop in kept:
        crop_path = resolve_workflow_artifact(
            root,
            conversation_id,
            run_id,
            crop["crop"],
        )
        image = _read_image(crop_path)
        classification = classifier.classify(image)
        ocr_text = None
        if classification.label in {"hop", "vi"}:
            if ocr is None:
                from app.services.ocr import MedicineOcr

                ocr = MedicineOcr()
            ocr_text = ocr.read(image).text or None
        group_id = assignments_by_id[crop["crop_id"]]
        row = {
            **crop,
            "group_id": group_id,
            "type": classification.label,
            "type_confidence": classification.confidence,
            "ocr_text": ocr_text,
        }
        classified_crops.append(row)
        grouped_crops.setdefault(group_id, []).append(row)

    groups = []
    for group_id, group_rows in sorted(grouped_crops.items()):
        labels = {row["type"] for row in group_rows}
        if len(labels) != 1:
            raise ValueError(
                    f"Nhóm {group_id} có các phần ảnh thuộc loại khác nhau; "
                    "hãy tách chúng sang các nhóm riêng."
            )
        label = next(iter(labels))
        groups.append({
            "group_id": group_id,
            "crop_ids": [row["crop_id"] for row in group_rows],
            "type": label,
            "ocr_options": list(dict.fromkeys(
                row["ocr_text"] for row in group_rows if row["ocr_text"]
            )),
            "candidates": [],
        })

    classifier_rows = [
        {
            "crop_id": row["crop_id"],
            "type": row["type"],
            "confidence": row["type_confidence"],
            "group_id": row["group_id"],
        }
        for row in classified_crops
    ]
    workflow.write_json("classifier/confirmed-crops.json", classifier_rows)
    workflow.add_step(
        "type_classification",
        "Nhận biết hộp, vỉ hay viên thuốc",
        "completed",
        f"Đã xử lý {len(classified_crops)} phần ảnh bạn đã chọn.",
        [workflow.artifact(
            "classifier/confirmed-crops.json",
            "Xem kết quả nhận biết",
        )],
    )

    ocr_rows = [
        {
            "crop_id": row["crop_id"],
            "group_id": row["group_id"],
            "text": row["ocr_text"] or "",
        }
        for row in classified_crops
        if row["type"] in {"hop", "vi"}
    ]
    if ocr_rows:
        workflow.write_json("ocr/confirmed-crops.json", ocr_rows)
        workflow.add_step(
            "ocr",
            "Đọc chữ trên hộp/vỉ",
            "completed",
            f"Đã đọc chữ từ {len(ocr_rows)} phần ảnh hộp/vỉ.",
            [workflow.artifact("ocr/confirmed-crops.json", "Xem nội dung đã đọc")],
        )

    pill_groups = [group for group in groups if group["type"] == "vien"]
    mobile_outputs = []
    if pill_groups:
        from app.services.pill_rag import PillRagService

        service = PillRagService.from_paths(
            index_path=root / "data" / "pill_index" / "pills.index",
            metadata_path=root / "data" / "pill_index" / "pills.json",
            knowledge_path=root / "data" / "medicine_knowledge" / "medicines.json",
            result_top_k=3,
        )
        metadata = json.loads(
            (root / "data" / "pill_index" / "pills.json").read_text(
                encoding="utf-8"
            )
        )
        reference_paths: dict[str, list[str]] = {}
        for item in metadata:
            reference_paths.setdefault(item["medicine_id"], []).append(
                item["image_path"]
            )

        mobile_artifacts = []
        for group in pill_groups:
            representative = next(
                row for row in classified_crops
                if row["crop_id"] == group["crop_ids"][0]
            )
            crop_path = resolve_workflow_artifact(
                root,
                conversation_id,
                run_id,
                representative["crop"],
            )
            result = service.search(_read_image(crop_path))
            for rank, candidate in enumerate(result.candidates[:3], 1):
                image_paths = list(
                    getattr(candidate, "matched_image_paths", ())
                )
                image_paths.extend(reference_paths.get(candidate.medicine_id, []))
                image_urls = []
                for image_rank, image_relative in enumerate(
                    dict.fromkeys(image_paths),
                    1,
                ):
                    if len(image_urls) == 2:
                        break
                    relative_path = Path(image_relative.replace("\\", "/"))
                    if relative_path.is_absolute() or ".." in relative_path.parts:
                        raise ValueError("Đường dẫn hình tham khảo không hợp lệ.")
                    reference_path = (root / relative_path).resolve()
                    if root.resolve() not in reference_path.parents:
                        raise ValueError(
                            "Hình tham khảo phải nằm trong thư mục dữ liệu."
                        )
                    reference_image = _read_image(reference_path)
                    artifact_path = (
                        f"mobilenet/references/group_{group['group_id']}_"
                        f"candidate_{rank}_{image_rank}.jpg"
                    )
                    workflow.write_image(artifact_path, reference_image)
                    artifact = workflow.artifact(
                        artifact_path,
                        (
                            f"Nhóm {group['group_id']} — thuốc gợi ý {rank}, "
                            f"hình {image_rank}"
                        ),
                    )
                    image_urls.append(artifact["url"])
                    mobile_artifacts.append(artifact)
                if not image_urls:
                    continue
                candidate_data = {
                    "medicine_id": candidate.medicine_id,
                    "medicine_name": candidate.medicine_name,
                    "similarity": candidate.similarity,
                    "image_url": image_urls[0],
                    "image_urls": image_urls,
                }
                group["candidates"].append(candidate_data)
            mobile_outputs.append({
                "group_id": group["group_id"],
                "crop_ids": group["crop_ids"],
                "threshold": result.threshold,
                "candidates": group["candidates"],
            })

        workflow.write_json("mobilenet/confirmed-crops.json", mobile_outputs)
        mobile_artifacts.append(workflow.artifact(
            "mobilenet/confirmed-crops.json",
            "Xem danh sách hình tham khảo",
        ))
        workflow.add_step(
            "mobilenet",
            "Tìm hình thuốc giống ảnh bạn gửi",
            "completed",
            f"Đã tìm tối đa 3 hình tham khảo cho {len(pill_groups)} nhóm thuốc.",
            mobile_artifacts,
        )

    state["stage"] = "awaiting_medicine_confirmation"
    state["classified_crops"] = classified_crops
    state["groups"] = groups
    _write_state(
        workflow,
        state,
        "Chờ bạn chọn tên thuốc",
        "warning",
        "Chọn hình thuốc giống nhất cho mỗi nhóm; với hộp hoặc vỉ, hãy xác nhận chữ đọc được.",
    )
    return {
        "stage": state["stage"],
        "conversation_id": conversation_id,
        "run_id": run_id,
        "question": state["question"],
        "message": (
            "Đã xem các phần ảnh bạn đã chọn. Hãy chọn hình thuốc giống nhất cho từng nhóm "
            "trong cửa sổ xác nhận trước khi tiếp tục."
        ),
        "groups": [
            {
                "group_id": group["group_id"],
                "crop_ids": group["crop_ids"],
                "type": group["type"],
                "ocr_options": group["ocr_options"],
                "candidates": group["candidates"],
                "crop_urls": [
                    workflow.artifact(
                        next(
                            row["crop"] for row in classified_crops
                            if row["crop_id"] == crop_id
                        ),
                        f"Phần ảnh {crop_id}",
                    )["url"]
                    for crop_id in group["crop_ids"]
                ],
            }
            for group in groups
        ],
        "workflow_run": workflow.response_data(),
    }


def confirm_medicine_matches(
    root: Path,
    conversation_id: str,
    run_id: str,
    choices: list[dict[str, Any]],
) -> dict[str, Any]:
    workflow, state = _load_state(root, conversation_id, run_id)
    if state.get("stage") != "awaiting_medicine_confirmation":
        raise ValueError("Luồng này chưa đến bước xác nhận thuốc.")
    groups = state.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("Không có nhóm ảnh nào để xác nhận.")

    expected_ids = {group["group_id"] for group in groups}
    choice_ids = [choice.get("group_id") for choice in choices]
    if len(choice_ids) != len(set(choice_ids)) or set(choice_ids) != expected_ids:
        raise ValueError("Phải xác nhận từng nhóm đúng một lần.")

    choices_by_id = {choice["group_id"]: choice for choice in choices}
    selected_names = []
    selected_rows = []
    selected_candidate_groups = []
    ranked_candidate_names = set()
    for group in groups:
        choice = choices_by_id[group["group_id"]]
        selection = choice.get("selection")
        if group["type"] == "vien":
            allowed = {
                candidate["medicine_id"]: candidate["medicine_name"]
                for candidate in group["candidates"]
            }
            if selection and selection not in allowed and selection != "__none__":
                raise ValueError("Thuốc được chọn không thuộc top ứng viên của nhóm.")
            selected_name = (
                allowed.get(selection)
                if selection and selection != "__none__"
                else None
            )
        else:
            allowed_ocr = set(group["ocr_options"])
            if selection and selection not in allowed_ocr and selection != "__none__":
                raise ValueError("Nội dung bạn chọn không thuộc nhóm ảnh này.")
            selected_name = (
                selection
                if selection and selection != "__none__"
                else None
            )

        selected_rows.append({
            "group_id": group["group_id"],
            "crop_ids": group["crop_ids"],
            "medicine_name": selected_name,
            "confirmed": selected_name is not None,
        })
        if selected_name:
            if selected_name not in selected_names:
                selected_names.append(selected_name)
            if (
                group["type"] == "vien"
                and selected_name not in ranked_candidate_names
            ):
                candidate = next(
                    (
                        item
                        for item in group["candidates"]
                        if item["medicine_id"] == selection
                    ),
                    None,
                )
                if candidate:
                    selected_candidate_groups.append([{
                        "medicine_name": selected_name,
                        "similarity": candidate.get("similarity"),
                        "source": "image-rag",
                    }])
                    ranked_candidate_names.add(selected_name)

    question = state.get("question")
    history = state.get("history")
    if not isinstance(question, str) or not isinstance(history, list):
        raise ValueError("Câu hỏi hoặc lịch sử của workflow không hợp lệ.")

    workflow.write_json("confirmation/selected-medicines.json", selected_rows)
    workflow.add_step(
        "medicine_confirmation",
        "Xác nhận tên thuốc từ ảnh mẫu",
        "completed",
        f"Đã xác nhận {len(selected_names)} tên thuốc; các nhóm còn lại được đánh dấu không khớp.",
        [workflow.artifact(
            "confirmation/selected-medicines.json",
            "Xem các lựa chọn đã xác nhận",
        )],
    )

    text_sections = []
    sources = []
    display_names: dict[str, str] = {}
    if selected_names:
        from app.services.text_rag import TextRagService

        text_rag = TextRagService.from_paths(
            index_path=root / "data" / "text_index" / "text.index",
            metadata_path=root / "data" / "text_index" / "text.json",
        )
        text_results = []
        for name in selected_names:
            answer, matched_name, source = text_rag.answer(question, name)
            if matched_name and (source or matched_name != name):
                display_names[name] = matched_name
            text_results.append({
                "medicine_name": name,
                "answer": answer,
                "source": source or None,
            })
            section = f"{name}:\n{answer}"
            if source:
                section += f"\nNguồn: {source}"
                sources.append(source)
            text_sections.append(section)
        workflow.write_json("text_search/results.json", text_results)
        workflow.add_step(
            "text_search",
            "Tra cứu thông tin thuốc",
            "completed",
            f"Đã truy vấn {len(text_results)} thuốc đã được người dùng xác nhận.",
            [workflow.artifact(
                "text_search/results.json",
                "Xem nội dung và nguồn tra cứu",
            )],
        )

    from app.services.graph_rag import GraphRagService

    graph_directory = root / "docs" / "graph-neo4j"
    graph = GraphRagService.from_csv(
        graph_directory / "support.csv",
        conflict_path=graph_directory / "conflict.csv",
    )
    graph_names = [
        display_names.get(name, name) for name in selected_names
    ]
    for candidate_group in selected_candidate_groups:
        candidate_name = candidate_group[0]["medicine_name"]
        candidate_group[0]["medicine_name"] = display_names.get(
            candidate_name,
            candidate_name,
        )
    graph_context = graph.context_for(graph_names)
    graph_warnings = []
    for index, first in enumerate(graph_names):
        for second in graph_names[index + 1:]:
            relation = graph.conflict_relation(first, second)
            if relation:
                graph_warnings.append(
                    f"Có thông tin cho thấy hai thuốc này có thể ảnh hưởng lẫn nhau "
                    f"nếu cả hai tên đều đúng: "
                    f"{relation.medicine} ↔ {relation.conflicts_with}: {relation.reason}"
                )
    candidate_combinations, combinations_truncated = rank_medicine_combinations(
        selected_candidate_groups,
        graph,
    )
    if combinations_truncated:
        graph_warnings.append(
            "Có quá nhiều tổ hợp đã xác nhận; chỉ các tổ hợp đầu được đối chiếu."
        )
    if (
        len(selected_candidate_groups) > 1
        and not candidate_combinations
        and graph_warnings
    ):
        graph_warnings.append(
            "Không đưa các lựa chọn này thành gợi ý dùng chung vì có thông tin "
            "cho thấy chúng có thể ảnh hưởng lẫn nhau; từng thuốc vẫn được tra cứu riêng."
        )
    workflow.write_json(
        "medicine_relations/results.json",
        {
            "medicine_names": selected_names,
            "relations": graph_context,
            "warnings": graph_warnings,
            "candidate_combinations": candidate_combinations,
        },
    )
    workflow.add_step(
        "medicine_relations",
        "Kiểm tra thông tin thuốc dùng cùng nhau",
        "warning" if graph_warnings else "completed",
        (
            "Có cảnh báo cần kiểm tra."
            if graph_warnings
            else f"Đã kiểm tra {len(selected_names)} thuốc đã xác nhận."
        ),
        [workflow.artifact(
            "medicine_relations/results.json",
            "Xem chi tiết kết quả",
        )],
    )

    if not selected_names:
        answer = (
            "Bạn đã đánh dấu các phần ảnh là không khớp với hình tham khảo hoặc không đọc "
            "được tên thuốc. Mình chưa tra cứu hay suy đoán tên thuốc nào. "
            "Bạn có thể gửi ảnh rõ hơn để thử lại."
        )
        model_name = "Trợ lý thuốc"
    else:
        from app.services.deepseek_chat import DeepSeekChatService

        context_parts = [
            "Các tên thuốc do người dùng xác nhận bằng cách so sánh với ảnh mẫu "
            "dataset (việc chọn ảnh không xác minh thành phần thuốc):\n"
            + "\n".join(f"- {name}" for name in selected_names),
            "Text RAG results:\n" + "\n\n".join(text_sections),
            graph_context,
        ]
        if candidate_combinations:
            context_parts.append(
                "Tổ hợp hình ảnh đã xác nhận và không có cảnh báo xung đột "
                "trong dữ liệu hiện có:\n"
                + "\n".join(
                    "- " + " + ".join(combination["medicine_names"])
                    for combination in candidate_combinations
                )
            )
        if graph_warnings:
            context_parts.append("Cảnh báo:\n" + "\n".join(graph_warnings))
        context = "\n\n".join(context_parts)
        for dataset_name, display_name in display_names.items():
            context = context.replace(dataset_name, display_name)
        service = DeepSeekChatService()

        def save_llm_request(payload: dict[str, Any]) -> None:
            workflow.write_json("assistant/llm_request.json", payload)

        answer = service.generate_from_context(
            question,
            context,
            history,
            additional_instruction=(
                "Treat every chosen image as a user-confirmed visual match to a "
                "dataset reference only, not as proof of the medicine's identity "
                "or contents. Do not diagnose or prescribe. Use only supplied "
                "Text RAG results and cite only supplied sources. Mention known "
                "interactions as unverified dataset warnings, never as proof a "
                "combination is safe. Answer the user's question directly in clear "
                "Vietnamese, using short sections or separate bullet points instead "
                "of one long paragraph. For each confirmed medicine, include the "
                "relevant use, ingredient or strength, and warnings only when those "
                "details appear in the supplied lookup results. If a detail is not "
                "available, say so plainly rather than guessing."
            ),
            on_request=save_llm_request,
        )
        workflow.add_step(
            "llm_request",
            "Chuẩn bị câu trả lời",
            "completed",
            "Đã chuẩn bị câu trả lời từ thông tin đã tra cứu.",
            [workflow.artifact(
                "assistant/llm_request.json",
                "Xem thông tin đã dùng để trả lời",
            )],
        )
        model_name = service.model

    workflow.write_json("assistant/answer.json", {
        "model": model_name,
        "answer": answer,
    })
    workflow.add_step(
        "assistant",
        "Câu trả lời cuối cùng",
        "completed",
        "Đã hoàn tất trả lời.",
        [workflow.artifact("assistant/answer.json", "Xem nội dung trả lời")],
    )
    state["stage"] = "completed"
    state["selected_medicines"] = selected_rows
    _write_state(
        workflow,
        state,
        "Quy trình xác nhận hoàn tất",
        "completed",
        "Đã hoàn thành các bước sau khi người dùng xác nhận.",
    )
    distinct_sources = list(dict.fromkeys(sources))
    return {
        "stage": "completed",
        "answer": answer,
        "medicine_name": (
            display_names.get(selected_names[0], selected_names[0])
            if len(selected_names) == 1
            else None
        ),
        "source": distinct_sources[0] if len(distinct_sources) == 1 else None,
        "image_status": "match" if selected_names else "unknown",
        "predictions": selected_rows,
        "graph_warnings": graph_warnings,
        "candidate_combinations": candidate_combinations,
        "workflow_run": workflow.response_data(),
    }
