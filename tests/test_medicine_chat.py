import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.main import app
from app.services import deepseek_chat
from app.services.semantic_intent_router import IntentDecision
from app.services.workflow_artifacts import WorkflowRunArtifacts


@pytest.fixture(autouse=True)
def isolate_workflow_runs(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        routes,
        "WorkflowRunArtifacts",
        lambda _project_root, conversation_id: WorkflowRunArtifacts(
            tmp_path,
            conversation_id,
        ),
    )


@pytest.fixture(autouse=True)
def use_test_intent_router(monkeypatch) -> None:
    def classify(question: str) -> IntentDecision:
        normalized = question.casefold().strip()
        if normalized in {
            "chào bạn!",
            "hi hello",
            "bạn là ai",
            "bạn là ai vậy?",
            "hi",
            "hello",
        }:
            return IntentDecision("greeting", 0.99)
        if "liệt kê" in normalized:
            return IntentDecision("medicine_list", 0.99)
        return IntentDecision("medicine_lookup", 0.99)

    monkeypatch.setattr(routes, "classify_intent", classify)


@pytest.mark.parametrize(
    "question",
    ["Chào bạn!", "hi hello", "bạn là ai", "bạn là ai vậy?"],
)
def test_medicine_chat_greeting_does_not_query_rag_or_call_deepseek(
    monkeypatch,
    question,
) -> None:
    monkeypatch.setattr(
        routes,
        "classify_intent",
        lambda question: IntentDecision("greeting", 0.99),
    )

    def unexpected_call(*args, **kwargs):
        raise AssertionError("A greeting must not trigger medicine retrieval.")

    monkeypatch.setattr(routes, "_graph_rag_service", unexpected_call)
    monkeypatch.setattr(routes, "_text_rag_service", unexpected_call)
    monkeypatch.setattr(deepseek_chat, "DeepSeekChatService", unexpected_call)

    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={"question": question},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["image_status"] == "not_run"
    assert result["medicine_name"] is None
    assert "Vitamin C" not in result["answer"]
    assert "Trợ lý thông tin thuốc" in result["answer"]
    assert [step["key"] for step in result["workflow_run"]["steps"]] == [
        "chat_input",
        "intent_routing",
        "assistant",
    ]


@pytest.mark.parametrize(
    ("decision", "fallback"),
    [
        (IntentDecision("general_chat", 0.92), False),
        (IntentDecision(None, 0.31), True),
    ],
)
def test_general_chat_route_skips_local_medicine_retrieval(
    monkeypatch,
    decision,
    fallback,
) -> None:
    calls = {}

    class FakeDeepSeek:
        model = "test-deepseek"

        def generate_general_response(self, question, history=None):
            calls["question"] = question
            calls["history"] = history
            return "Semantic Router giúp chọn luồng phù hợp."

    def unexpected_call(*args, **kwargs):
        raise AssertionError("General chat must not query local medicine data.")

    monkeypatch.setattr(routes, "classify_intent", lambda question: decision)
    monkeypatch.setattr(routes, "_graph_rag_service", unexpected_call)
    monkeypatch.setattr(routes, "_text_rag_service", unexpected_call)
    monkeypatch.setattr(deepseek_chat, "DeepSeekChatService", FakeDeepSeek)

    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={
            "question": "Cách nào phân biệt message chat thường với câu cần tra local?",
            "history": json.dumps([
                {"role": "user", "parts": [{"text": "Dạ anh ơi"}]},
            ]),
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["answer"] == "Semantic Router giúp chọn luồng phù hợp."
    assert calls["question"].startswith("Cách nào phân biệt")
    assert len(calls["history"]) == 1
    workflow = result["workflow_run"]
    assert [step["key"] for step in workflow["steps"]] == [
        "chat_input",
        "intent_routing",
        "assistant",
    ]
    run_directory = Path(workflow["folder_path"])
    assert not (run_directory / "text_search").exists()
    assert not (run_directory / "medicine_relations").exists()
    intent_result = json.loads(
        (run_directory / "intent_routing" / "results.json").read_text(
            encoding="utf-8"
        )
    )
    assert intent_result["fallback"] is fallback


def test_medicine_chat_groups_turns_under_the_same_conversation_folder() -> None:
    conversation_id = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    client = TestClient(app)
    first = client.post(
        "/api/v1/medicine-chat",
        data={"question": "hi", "conversation_id": conversation_id},
    )
    second = client.post(
        "/api/v1/medicine-chat",
        data={"question": "hello", "conversation_id": conversation_id},
    )

    assert first.status_code == second.status_code == 200
    first_workflow = first.json()["workflow_run"]
    second_workflow = second.json()["workflow_run"]
    assert first_workflow["conversation_id"] == conversation_id
    assert second_workflow["conversation_id"] == conversation_id
    assert Path(first_workflow["folder_path"]).parent == Path(
        second_workflow["folder_path"]
    ).parent
    assert len(list(Path(second_workflow["folder_path"]).parent.iterdir())) == 3


def test_medicine_chat_uses_history_for_text_only_retrieval(monkeypatch) -> None:
    calls: dict[str, object] = {}

    class FakeGraph:
        def mentioned_medicines(self, text: str) -> list[str]:
            calls["lookup_text"] = text
            return ["Cefpobiotic 200", "Kremil-S"]

        def context_for(self, medicine_names: list[str]) -> str:
            calls["graph_names"] = medicine_names
            return "Graph RAG evidence for the named medicines."

        def conflict_relation(self, first: str, second: str):
            return SimpleNamespace(
                medicine=first,
                conflicts_with=second,
                reason="xung đột test",
            )

    class FakeTextRag:
        def answer(self, question: str, medicine_name: str | None = None):
            calls.setdefault("rag_names", []).append(medicine_name)
            return f"Text RAG for {medicine_name}", medicine_name or "", "source.csv"

    class FakeDeepSeek:
        model = "test-deepseek"

        def generate_from_context(
            self,
            question,
            context,
            history=None,
            additional_instruction=None,
            on_request=None,
        ):
            calls["question"] = question
            calls["context"] = context
            calls["history"] = history
            calls["instruction"] = additional_instruction
            if on_request is not None:
                on_request({"model": self.model, "messages": []})
            return "Mình sẽ kiểm tra thông tin hai thuốc."

    monkeypatch.setattr(routes, "_graph_rag_service", lambda root: FakeGraph())
    monkeypatch.setattr(routes, "_text_rag_service", lambda: FakeTextRag())
    monkeypatch.setattr(deepseek_chat, "DeepSeekChatService", FakeDeepSeek)

    history = [{"role": "user", "parts": [{"text": "Tôi có thuốc Kremil-S."}]}]
    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={
            "question": "Tôi đang dùng Cefpobiotic 200 và Kremil-S.",
            "history": json.dumps(history),
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["image_status"] == "not_run"
    assert result["answer"] == "Mình sẽ kiểm tra thông tin hai thuốc."
    workflow = result["workflow_run"]
    workflow_steps = {step["key"] for step in workflow["steps"]}
    assert {
        "text_search",
        "medicine_relations",
        "llm_request",
        "assistant",
    } <= workflow_steps
    run_directory = Path(workflow["folder_path"])
    assert (run_directory / "text_search" / "results.json").is_file()
    assert (run_directory / "input" / "request.json").is_file()
    assert (run_directory / "medicine_relations" / "results.json").is_file()
    llm_request = json.loads(
        (run_directory / "assistant" / "llm_request.json").read_text(
            encoding="utf-8"
        )
    )
    assert llm_request == {"model": "test-deepseek", "messages": []}
    assert (run_directory / "assistant" / "answer.json").is_file()
    request_step = next(
        step for step in workflow["steps"] if step["key"] == "llm_request"
    )
    assert request_step["artifacts"][0]["label"] == "Xem nội dung gửi cho LLM"
    assert calls["history"] == history
    assert calls["rag_names"] == ["Cefpobiotic 200", "Kremil-S"]
    assert "Graph RAG evidence" in calls["context"]
    assert "Cefpobiotic 200" in calls["lookup_text"]
    assert "Kremil-S" in calls["lookup_text"]
    assert "Do not use technical terms" in calls["instruction"]


@pytest.mark.parametrize(
    ("question", "classified_intent", "history"),
    [
        (
            "Thuốc này hạn chế uống với thuốc nào hay bệnh gì không nên uống?",
            "medicine_list",
            [
                {
                    "role": "model",
                    "parts": [{"text": "Lopradium là ứng viên chưa xác nhận."}],
                }
            ],
        ),
        (
            "Có tiêu chảy luôn",
            "general_chat",
            [
                {
                    "role": "model",
                    "parts": [{
                        "text": "Bạn bị tiêu chảy mấy ngày rồi, có sốt hay "
                        "phân có máu không?"
                    }],
                }
            ],
        ),
        (
            "tra cứu Glotadol 650 ở đâu bạn có",
            "medicine_lookup",
            [],
        ),
        ("tóm lại trị bệnh gì", "medicine_list", []),
        ("vậy tóm lại liều thuốc trên trị bệnh gì", "medicine_list", []),
    ],
)
def test_candidate_follow_up_routes_to_medicine_lookup(
    monkeypatch,
    question,
    classified_intent,
    history,
) -> None:
    calls: dict[str, object] = {"rag_names": []}

    class FakeGraph:
        def mentioned_medicines(self, text: str) -> list[str]:
            return []

        def context_for(self, medicine_names: list[str]) -> str:
            calls["graph_names"] = medicine_names
            return "Graph context for Lopradium."

        def conflict_relation(self, first: str, second: str):
            return None

    class FakeTextRag:
        def answer(self, question: str, medicine_name: str | None = None):
            calls["rag_names"].append(medicine_name)
            return (
                f"{medicine_name} safety information.",
                medicine_name or "Lopradium",
                "guide.csv",
            )

        def find_medicines_mentioned(self, text: str):
            return ["Glotadol 650"] if "glotadol" in text.casefold() else []

        def find_medicines_by_indication(self, question: str):
            raise AssertionError("Candidate follow-ups must not use medicine-list search.")

    class FakeDeepSeek:
        model = "test-deepseek"

        def generate_from_context(
            self,
            question,
            context,
            history=None,
            additional_instruction=None,
            on_request=None,
        ):
            calls["context"] = context
            calls["instruction"] = additional_instruction
            if on_request is not None:
                on_request({"model": self.model, "messages": []})
            return "Đã tra cứu thông tin Lopradium."

    monkeypatch.setattr(
        routes,
        "classify_intent",
        lambda text: IntentDecision(classified_intent, 0.8),
    )
    monkeypatch.setattr(routes, "_graph_rag_service", lambda root: FakeGraph())
    monkeypatch.setattr(routes, "_text_rag_service", lambda: FakeTextRag())
    monkeypatch.setattr(deepseek_chat, "DeepSeekChatService", FakeDeepSeek)
    monkeypatch.setattr(
        routes,
        "previous_image_candidates",
        lambda root, conversation_id: ["Lopradium"],
    )

    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={
            "question": question,
            "history": json.dumps(history),
            "medicine_candidates": json.dumps(["Lopradium"]),
        },
    )

    assert response.status_code == 200
    result = response.json()
    run_directory = Path(result["workflow_run"]["folder_path"])
    intent = json.loads(
        (run_directory / "intent_routing" / "results.json").read_text(
            encoding="utf-8"
        )
    )
    assert intent["intent"] == "medicine_lookup"
    assert intent["routing_source"] == (
        "semantic_router"
        if question == "tra cứu Glotadol 650 ở đâu bạn có"
        else "previous_image_candidates"
    )
    intent_step = next(
        step
        for step in result["workflow_run"]["steps"]
        if step["key"] == "intent_routing"
    )
    assert intent_step["summary"] == (
        "Đã nhận diện yêu cầu: Tra cứu thông tin thuốc."
        if question == "tra cứu Glotadol 650 ở đâu bạn có"
        else "Đang tiếp tục tra cứu thuốc đã nhận diện từ ảnh trước."
    )
    expected_name = (
        "Glotadol 650"
        if "Glotadol" in question
        else "Lopradium"
    )
    assert calls["rag_names"] == [expected_name]
    assert (run_directory / "text_search" / "results.json").is_file()
    assert not (run_directory / "indication_search").exists()
    if "ở đâu" in question:
        assert expected_name in result["answer"]
        assert "guide.csv" in result["answer"]
        assert not (run_directory / "assistant" / "llm_request.json").exists()
    else:
        assert "do not append dosage forms" in calls["instruction"]


@pytest.mark.parametrize(
    "question",
    [
        "trích dẫn tài liệu",
        "ở đâu bạn có thông tin này",
        "thông tin từ đâu ra",
        "trích đâu ra",
    ],
)
def test_citation_follow_up_returns_sources_from_previous_candidates(
    monkeypatch,
    question,
) -> None:
    calls = {"queried_names": []}

    class FakeGraph:
        def mentioned_medicines(self, text: str) -> list[str]:
            return []

        def context_for(self, medicine_names: list[str]) -> str:
            return ""

        def conflict_relation(self, first: str, second: str):
            return None

    class FakeTextRag:
        def answer(self, question: str, medicine_name: str | None = None):
            calls["queried_names"].append(medicine_name)
            sources = {
                "Glotadol 650": "Tờ hướng dẫn sử dụng Glotadol 650",
                "Bivouri 80": "Tờ hướng dẫn sử dụng Bivouri 80",
                "Methylprednisolon 4": "Tờ hướng dẫn sử dụng Methylprednisolon 4",
                "Medexa": "Ảnh HOP: Hop_DiUngDa_Medexa_005",
            }
            return (
                f"{medicine_name} - Chỉ định: thông tin tra cứu.",
                medicine_name or "",
                sources.get(medicine_name or "", ""),
            )

        def find_medicines_mentioned(self, text: str):
            return []

        def find_medicines_by_indication(self, question: str):
            raise AssertionError("Citation follow-ups must retrieve named sources.")

    def unexpected_deepseek(*args, **kwargs):
        raise AssertionError("Citation responses must use retrieved local sources.")

    monkeypatch.setattr(
        routes,
        "classify_intent",
        lambda question: IntentDecision(None, 0.2),
    )
    monkeypatch.setattr(routes, "_graph_rag_service", lambda root: FakeGraph())
    monkeypatch.setattr(routes, "_text_rag_service", lambda: FakeTextRag())
    monkeypatch.setattr(deepseek_chat, "DeepSeekChatService", unexpected_deepseek)
    monkeypatch.setattr(
        routes,
        "previous_image_candidates",
        lambda root, conversation_id: ["Glotadol 650"],
    )
    monkeypatch.setattr(
        routes,
        "previous_image_text_sources",
        lambda root, conversation_id: pytest.fail(
            "The previous answer should be revalidated against local data."
        ),
    )

    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={
            "question": question,
            "medicine_candidates": json.dumps([]),
            "history": json.dumps([
                {
                    "role": "model",
                    "parts": [{
                        "text": (
                            "Công dụng ghi nhận:\n"
                            "- **Glotadol 650**: giảm đau.\n"
                            "Riêng **Bivouri 80** và **Methylprednisolon 4** "
                            "được nhắc ở câu trước. **Medexa** chỉ là tên gợi ý "
                            "từ ảnh."
                        )
                    }],
                }
            ]),
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert "Tờ hướng dẫn sử dụng Glotadol 650" in result["answer"]
    assert "Bivouri 80" in result["answer"]
    assert "Tờ hướng dẫn sử dụng Bivouri 80" in result["answer"]
    assert "Methylprednisolon 4" in result["answer"]
    assert "Tờ hướng dẫn sử dụng Methylprednisolon 4" in result["answer"]
    assert "Chỉ có ảnh bao bì tham khảo" in result["answer"]
    assert "Ảnh HOP: Hop_DiUngDa_Medexa_005" in result["answer"]
    assert "không chứng minh công dụng" in result["answer"]
    assert "Zecein 80" not in result["answer"]
    assert "Tài liệu tra cứu được" in result["answer"]
    assert result["source"] is None
    step_keys = [step["key"] for step in result["workflow_run"]["steps"]]
    assert "text_search" in step_keys
    assert "llm_request" not in step_keys
    assert step_keys[-1] == "assistant"
    assert calls["queried_names"] == [
        "Glotadol 650",
        "Bivouri 80",
        "Methylprednisolon 4",
        "Medexa",
    ]


def test_source_follow_up_finds_medicine_named_in_current_question(
    monkeypatch,
) -> None:
    class FakeGraph:
        def mentioned_medicines(self, text: str) -> list[str]:
            return []

        def context_for(self, medicine_names: list[str]) -> str:
            return ""

        def conflict_relation(self, first: str, second: str):
            return None

    class FakeTextRag:
        def find_medicines_mentioned(self, text: str) -> list[str]:
            return ["Mexcold 650"] if "mexcold" in text.casefold() else []

        def answer(self, question: str, medicine_name: str | None = None):
            assert medicine_name == "Mexcold 650"
            return (
                "Mexcold 650 - Chỉ định: giảm đau và hạ sốt.",
                "Mexcold 650",
                "Tờ hướng dẫn sử dụng Mexcold 650",
            )

        def find_medicines_by_indication(self, question: str):
            raise AssertionError("A source question should not search indications.")

    def unexpected_deepseek(*args, **kwargs):
        raise AssertionError("Source follow-ups should use local citations.")

    monkeypatch.setattr(
        routes,
        "classify_intent",
        lambda question: IntentDecision(None, 0.2),
    )
    monkeypatch.setattr(routes, "_graph_rag_service", lambda root: FakeGraph())
    monkeypatch.setattr(routes, "_text_rag_service", lambda: FakeTextRag())
    monkeypatch.setattr(deepseek_chat, "DeepSeekChatService", unexpected_deepseek)
    monkeypatch.setattr(
        routes,
        "previous_image_candidates",
        lambda root, conversation_id: None,
    )
    monkeypatch.setattr(
        routes,
        "previous_image_text_sources",
        lambda root, conversation_id: None,
    )

    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={"question": "Mexcold 650 từ đâu có"},
    )

    assert response.status_code == 200
    result = response.json()
    assert "Tờ hướng dẫn sử dụng Mexcold 650" in result["answer"]
    assert "Mình chưa tìm thấy nguồn tài liệu" not in result["answer"]
    assert result["medicine_name"] == "Mexcold 650"


def test_source_follow_up_uses_medicines_from_previous_list_answer(
    monkeypatch,
) -> None:
    queried_names = []
    known_names = ["Zinc", "Berberin", "Loperamide Stella"]

    class FakeGraph:
        def mentioned_medicines(self, text: str) -> list[str]:
            return []

        def context_for(self, medicine_names: list[str]) -> str:
            return ""

        def conflict_relation(self, first: str, second: str):
            return None

    class FakeTextRag:
        def find_medicines_mentioned(self, text: str) -> list[str]:
            return [name for name in known_names if name.casefold() in text.casefold()]

        def answer(self, question: str, medicine_name: str | None = None):
            queried_names.append(medicine_name)
            return (
                f"{medicine_name} - Chỉ định: thông tin trong tờ hướng dẫn.",
                medicine_name or "",
                f"Tờ hướng dẫn sử dụng {medicine_name}",
            )

    monkeypatch.setattr(
        routes,
        "classify_intent",
        lambda question: IntentDecision("greeting", 0.99),
    )
    monkeypatch.setattr(routes, "_graph_rag_service", lambda root: FakeGraph())
    monkeypatch.setattr(routes, "_text_rag_service", lambda: FakeTextRag())
    monkeypatch.setattr(
        routes,
        "previous_image_candidates",
        lambda root, conversation_id: None,
    )
    monkeypatch.setattr(
        deepseek_chat,
        "DeepSeekChatService",
        lambda: pytest.fail("A citation follow-up must not generate a generic reply."),
    )

    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={
            "question": "Từ đâu mà bạn có trích dẫn nguồn gốc từ đâu tài liệu từ đâu",
            "history": json.dumps([
                {
                    "role": "model",
                    "parts": [{
                        "text": (
                            "Trong dữ liệu hiện có:\n"
                            "- **Zinc** — hỗ trợ tiêu chảy\n"
                            "- **Berberin** — thông tin công dụng\n"
                            "- **Loperamide Stella** — thông tin công dụng"
                        )
                    }],
                }
            ]),
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert all(f"Tờ hướng dẫn sử dụng {name}" in result["answer"] for name in known_names)
    assert "Chào bạn!" not in result["answer"]
    assert queried_names == known_names
    step_keys = [step["key"] for step in result["workflow_run"]["steps"]]
    assert "text_search" in step_keys
    assert "llm_request" not in step_keys


def test_medicine_chat_rejects_malformed_history() -> None:
    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={"question": "Tôi muốn hỏi về thuốc.", "history": "not-json"},
    )

    assert response.status_code == 400
    assert "valid JSON" in response.json()["detail"]


def test_medicine_chat_rejects_images_that_skip_confirmation() -> None:
    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={"question": "Thuốc này là gì?"},
        files={"image": ("pill.png", b"image-bytes", "image/png")},
    )

    assert response.status_code == 409
    assert "xác nhận crop" in response.json()["detail"]


def test_medicine_chat_blocks_text_while_confirmation_is_pending(monkeypatch) -> None:
    monkeypatch.setattr(
        routes,
        "pending_confirmation_stage",
        lambda root, conversation_id: "awaiting_crop_confirmation",
    )
    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={
            "question": "Tiếp tục",
            "conversation_id": "a" * 32,
        },
    )

    assert response.status_code == 409
    assert "bước xác nhận đang chờ" in response.json()["detail"]


def test_confirm_crops_endpoint_requires_explicit_group_or_discard(
    monkeypatch,
) -> None:
    calls = {}

    def fake_confirm(root, conversation_id, run_id, assignments):
        calls["assignments"] = assignments
        return {"stage": "awaiting_medicine_confirmation"}

    monkeypatch.setattr(routes, "confirm_yolo_crops", fake_confirm)
    response = TestClient(app).post(
        "/api/v1/medicine-workflow/confirm-crops",
        json={
            "conversation_id": "a" * 32,
            "run_id": "b" * 32,
            "assignments": [
                {"crop_id": 1, "group_id": 2},
                {"crop_id": 2, "group_id": None},
            ],
        },
    )

    assert response.status_code == 200
    assert calls["assignments"] == [
        {"crop_id": 1, "group_id": 2},
        {"crop_id": 2, "group_id": None},
    ]


def test_cancel_confirmation_endpoint_releases_pending_workflow(
    monkeypatch,
) -> None:
    calls = {}

    def fake_cancel(root, conversation_id, run_id):
        calls["request"] = (conversation_id, run_id)
        return {"stage": "cancelled"}

    monkeypatch.setattr(routes, "cancel_confirmation", fake_cancel)
    response = TestClient(app).post(
        "/api/v1/medicine-workflow/cancel",
        json={
            "conversation_id": "a" * 32,
            "run_id": "b" * 32,
        },
    )

    assert response.status_code == 200
    assert response.json() == {"stage": "cancelled"}
    assert calls["request"] == ("a" * 32, "b" * 32)


def test_confirm_matches_endpoint_requires_one_choice_per_group(
    monkeypatch,
) -> None:
    calls = {}

    def fake_confirm(root, conversation_id, run_id, choices):
        calls["choices"] = choices
        return {"stage": "completed", "answer": "Done."}

    monkeypatch.setattr(routes, "confirm_medicine_matches", fake_confirm)
    response = TestClient(app).post(
        "/api/v1/medicine-workflow/confirm-matches",
        json={
            "conversation_id": "a" * 32,
            "run_id": "b" * 32,
            "choices": [
                {"group_id": 1, "selection": "medicine-1"},
                {"group_id": 2, "selection": "__none__"},
            ],
        },
    )

    assert response.status_code == 200
    assert calls["choices"] == [
        {"group_id": 1, "selection": "medicine-1"},
        {"group_id": 2, "selection": "__none__"},
    ]


def test_medicine_chat_does_not_return_unrelated_text_rag_medicine(monkeypatch) -> None:
    calls = {}

    class FakeGraph:
        def mentioned_medicines(self, text: str) -> list[str]:
            calls["lookup_text"] = text
            return []

    class UnexpectedTextRag:
        def answer(self, question: str, medicine_name: str | None = None):
            raise AssertionError("Do not search medicines without a named drug.")

    class UnexpectedDeepSeek:
        def __init__(self):
            raise AssertionError("A missing medicine name should ask a follow-up.")

    monkeypatch.setattr(routes, "_graph_rag_service", lambda root: FakeGraph())
    monkeypatch.setattr(routes, "_text_rag_service", UnexpectedTextRag)
    monkeypatch.setattr(
        deepseek_chat,
        "DeepSeekChatService",
        UnexpectedDeepSeek,
    )

    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={
            "question": "thuốc đau tiêu chảy",
            "history": json.dumps([
                {"role": "model", "parts": [{"text": "Có Glotadol 650."}]},
            ]),
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["medicine_name"] is None
    assert "tên thuốc cụ thể" in result["answer"]
    assert "Glotadol" not in result["answer"]
    assert [step["key"] for step in result["workflow_run"]["steps"]] == [
        "chat_input",
        "intent_routing",
        "medicine_lookup",
        "assistant",
    ]
    assert "Glotadol" not in calls["lookup_text"]
    assert not (Path(result["workflow_run"]["folder_path"]) / "text_search").exists()


def test_explicit_diarrhea_list_overrides_general_chat(monkeypatch) -> None:
    class FakeTextRag:
        def find_medicines_by_indication(self, question: str) -> list:
            assert question == "Thuốc tiêu chảy liệt kê các loại thuốc tiêu chảy"
            return []

    monkeypatch.setattr(routes, "classify_intent", lambda question: IntentDecision("general_chat", 0.92))
    monkeypatch.setattr(routes, "_text_rag_service", FakeTextRag)

    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={"question": "Thuốc tiêu chảy liệt kê các loại thuốc tiêu chảy"},
    )

    assert response.status_code == 200
    result = response.json()
    workflow = result["workflow_run"]
    assert "chưa tìm thấy thông tin công dụng" in result["answer"].casefold()
    assert [step["key"] for step in workflow["steps"]] == [
        "chat_input",
        "intent_routing",
        "local_indication_search",
        "assistant",
    ]
    intent = json.loads(
        (
            Path(workflow["folder_path"]) / "intent_routing" / "results.json"
        ).read_text(encoding="utf-8")
    )
    assert intent["routing_source"] == "explicit_medicine_list_request"


def test_medicine_list_request_searches_only_local_indications(monkeypatch) -> None:
    from app.services.text_rag import TextChunk

    class FakeTextRag:
        def find_medicines_by_indication(self, question: str) -> list[TextChunk]:
            assert question == "liệt kê thuốc tiêu chảy"
            return [
                TextChunk(
                    "Berberin",
                    "Chỉ định",
                    "Điều trị tiêu chảy do nhiễm khuẩn",
                    "Tờ hướng dẫn Berberin",
                ),
            ]

    def unexpected_call(*args, **kwargs):
        raise AssertionError("A local list request must not use other retrieval.")

    monkeypatch.setattr(routes, "_text_rag_service", FakeTextRag)
    monkeypatch.setattr(routes, "_graph_rag_service", unexpected_call)
    monkeypatch.setattr(deepseek_chat, "DeepSeekChatService", unexpected_call)

    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={"question": "liệt kê thuốc tiêu chảy"},
    )

    assert response.status_code == 200
    result = response.json()
    assert "Berberin" in result["answer"]
    assert "không phải khuyến nghị tự dùng" in result["answer"]
    assert [step["key"] for step in result["workflow_run"]["steps"]] == [
        "chat_input",
        "intent_routing",
        "local_indication_search",
        "assistant",
    ]


def test_partial_medicine_name_follow_up_overrides_list_route(monkeypatch) -> None:
    class FakeGraph:
        def mentioned_medicines(self, text: str) -> list[str]:
            return []

    class FakeTextRag:
        def find_medicines_by_name_fragment(self, fragment: str) -> list[str]:
            assert fragment == "agi"
            return ["Agi-Neurin", "Agimepzol 20"]

    monkeypatch.setattr(
        routes,
        "classify_intent",
        lambda question: IntentDecision("medicine_list", 0.83),
    )
    monkeypatch.setattr(routes, "_graph_rag_service", lambda root: FakeGraph())
    monkeypatch.setattr(
        routes,
        "previous_image_candidates",
        lambda root, conversation_id: [],
    )
    monkeypatch.setattr(routes, "_text_rag_service", FakeTextRag)

    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={"question": "thuốc tên agi hay gì đó trị quên rồi"},
    )

    assert response.status_code == 200
    result = response.json()
    assert "Agi-Neurin" in result["answer"]
    assert "Agimepzol 20" in result["answer"]
    assert "Bạn nhận ra tên nào không?" in result["answer"]
    intent = json.loads(
        (
            Path(result["workflow_run"]["folder_path"])
            / "intent_routing"
            / "results.json"
        ).read_text(encoding="utf-8")
    )
    assert intent["intent"] == "medicine_lookup"
    assert intent["routing_source"] == "medicine_name_recall"


def test_follow_up_uses_candidates_from_previous_image(monkeypatch) -> None:
    calls: dict[str, object] = {"rag_names": []}

    class FakeGraph:
        def mentioned_medicines(self, text: str) -> list[str]:
            return []

        def context_for(self, medicine_names: list[str]) -> str:
            calls["graph_names"] = medicine_names
            return "Local medicine relationship context."

        def conflict_relation(self, first: str, second: str):
            return None

    class FakeTextRag:
        def answer(self, question: str, medicine_name: str | None = None):
            calls["rag_names"].append(medicine_name)
            return f"Local information for {medicine_name}.", medicine_name or "", "guide.csv"

    class FakeDeepSeek:
        model = "test-deepseek"

        def generate_from_context(
            self,
            question,
            context,
            history=None,
            additional_instruction=None,
            on_request=None,
        ):
            calls["context"] = context
            calls["instruction"] = additional_instruction
            if on_request is not None:
                on_request({"model": self.model, "messages": []})
            return "Mexcold 650 có thông tin giảm đau răng trong dữ liệu."

    monkeypatch.setattr(routes, "_graph_rag_service", lambda root: FakeGraph())
    monkeypatch.setattr(routes, "_text_rag_service", lambda: FakeTextRag())
    monkeypatch.setattr(deepseek_chat, "DeepSeekChatService", FakeDeepSeek)
    monkeypatch.setattr(
        routes,
        "previous_image_candidates",
        lambda root, conversation_id: ["Agi-Neurin", "Mexcold 650"],
    )

    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={
            "question": "Mình nhớ mua để trị đau răng, bạn thấy sao?",
            "history": json.dumps([
                {"role": "user", "parts": [{"text": "Thuốc gì?"}]},
                {
                    "role": "model",
                    "parts": [{"text": "Agi-Neurin và Mexcold 650 là ứng viên từ ảnh."}],
                },
            ]),
            "medicine_candidates": json.dumps(["Viên 1"]),
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["answer"].startswith("Mexcold 650")
    text_rag_step = next(
        step
        for step in result["workflow_run"]["steps"]
        if step["key"] == "text_search"
    )
    assert text_rag_step["label"] == "Text RAG — tra cứu thông tin thuốc"
    assert text_rag_step["summary"] == "Đã truy vấn 2 thuốc trong kho Text RAG."
    assert calls["rag_names"] == ["Agi-Neurin", "Mexcold 650"]
    assert calls["graph_names"] == ["Agi-Neurin", "Mexcold 650"]
    assert "unconfirmed candidates" in calls["context"]
    assert "do not ask the user to repeat their names" in calls["instruction"]
    lookup = json.loads(
        (
            Path(result["workflow_run"]["folder_path"])
            / "medicine_lookup"
            / "results.json"
        ).read_text(encoding="utf-8")
    )
    assert lookup["source"] == "previous_image_candidates"

    monkeypatch.setattr(
        routes,
        "previous_image_candidates",
        lambda root, conversation_id: ["Lopradium"],
    )
    single_medicine_response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={
            "question": "Thuốc này có xung đột với gì?",
            "history": json.dumps([
                {"role": "user", "parts": [{"text": "Thuốc gì?"}]},
                {
                    "role": "model",
                    "parts": [{"text": "Lopradium là ứng viên từ ảnh."}],
                },
            ]),
            "medicine_candidates": json.dumps(["Viên 1"]),
        },
    )

    assert single_medicine_response.status_code == 200
    relation_step = next(
        step
        for step in single_medicine_response.json()["workflow_run"]["steps"]
        if step["key"] == "medicine_relations"
    )
    assert relation_step["label"] == "Graph RAG — kiểm tra quan hệ/xung đột thuốc"
    assert relation_step["status"] == "warning"
    assert relation_step["summary"] == "Chưa đủ 2 thuốc để kiểm tra xung đột."


def test_packaging_follow_up_routes_candidates_to_text_rag(monkeypatch) -> None:
    calls: dict[str, object] = {"rag_names": []}

    class FakeGraph:
        def mentioned_medicines(self, text: str) -> list[str]:
            return []

        def context_for(self, medicine_names: list[str]) -> str:
            calls["graph_names"] = medicine_names
            return "No known medicine relationship."

        def conflict_relation(self, first: str, second: str):
            return None

    class FakeTextRag:
        def answer(self, question: str, medicine_name: str | None = None):
            calls["rag_names"].append(medicine_name)
            if medicine_name == "Vien_DauRang_Agi-Neurin_019":
                return "Bao bì: hộp trắng với mảng đỏ.", "Agi-Neurin", "HOP/Agi"
            return (
                "Bao bì: hộp nền trắng, mảng xanh dương.",
                "Mexcold 650",
                "HOP/Mexcold",
            )

    class FakeDeepSeek:
        model = "test-deepseek"

        def generate_general_response(self, question, history=None):
            calls["general_chat"] = True
            return "Không dùng local retrieval."

        def generate_from_context(
            self,
            question,
            context,
            history=None,
            additional_instruction=None,
            on_request=None,
        ):
            calls["context"] = context
            calls["instruction"] = additional_instruction
            if on_request is not None:
                on_request({"model": self.model, "messages": []})
            return "Mô tả hộp tìm thấy trong dữ liệu."

    monkeypatch.setattr(
        routes,
        "classify_intent",
        lambda question: IntentDecision(None, None),
    )
    monkeypatch.setattr(routes, "_graph_rag_service", lambda root: FakeGraph())
    monkeypatch.setattr(routes, "_text_rag_service", lambda: FakeTextRag())
    monkeypatch.setattr(deepseek_chat, "DeepSeekChatService", FakeDeepSeek)

    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={
            "question": "Hộp màu xanh dương trắng là thuốc nào?",
            "medicine_candidates": json.dumps([
                "Vien_DauRang_Agi-Neurin_019",
                "Vien_DauRang,viemXoang,dauNhuc_Mexcold650_028",
            ]),
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["answer"] == "Mô tả hộp tìm thấy trong dữ liệu."
    assert calls["rag_names"] == [
        "Vien_DauRang_Agi-Neurin_019",
        "Vien_DauRang,viemXoang,dauNhuc_Mexcold650_028",
    ]
    assert "Mexcold 650" in calls["context"]
    assert "mảng xanh dương" in calls["context"]
    assert "color alone" in calls["instruction"]
    assert "general_chat" not in calls
    workflow = result["workflow_run"]
    assert "medicine_lookup" in {
        step["key"] for step in workflow["steps"]
    }
    intent_result = json.loads(
        (
            Path(workflow["folder_path"])
            / "intent_routing"
            / "results.json"
        ).read_text(encoding="utf-8")
    )
    assert intent_result["intent"] == "medicine_lookup"
    assert intent_result["routing_source"] == "previous_image_candidates"
    assert intent_result["fallback"] is False


def test_follow_up_ignores_stale_candidates_when_latest_image_has_no_match(
    monkeypatch,
) -> None:
    class FakeGraph:
        def mentioned_medicines(self, text: str) -> list[str]:
            return []

    def unexpected_call(*args, **kwargs):
        raise AssertionError(
            "No medicine should be retrieved without a valid candidate."
        )

    monkeypatch.setattr(routes, "_graph_rag_service", lambda root: FakeGraph())
    monkeypatch.setattr(
        routes,
        "previous_image_candidates",
        lambda root, conversation_id: [],
    )
    monkeypatch.setattr(routes, "_text_rag_service", unexpected_call)
    monkeypatch.setattr(deepseek_chat, "DeepSeekChatService", unexpected_call)

    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={
            "question": "Mình nhớ mua để trị đau răng, bạn thấy sao?",
            "medicine_candidates": json.dumps(["NewArtisonicDanaph"]),
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert "Bạn muốn hỏi về thuốc nào?" in result["answer"]
    lookup = json.loads(
        (
            Path(result["workflow_run"]["folder_path"])
            / "medicine_lookup"
            / "results.json"
        ).read_text(encoding="utf-8")
    )
    assert lookup["source"] == "not_found"


def test_medicine_chat_returns_partial_workflow_when_answer_generation_fails(
    monkeypatch,
) -> None:
    class FakeGraph:
        def mentioned_medicines(self, text: str) -> list[str]:
            return ["Cefpobiotic 200"]

        def context_for(self, medicine_names: list[str]) -> str:
            return "No medicine relationship was found."

    class FakeTextRag:
        def answer(self, question: str, medicine_name: str | None = None):
            return "Retrieved medicine information.", "", "test-source"

    class MissingKeyDeepSeek:
        def __init__(self):
            raise RuntimeError("DEEPSEEK_API_KEY is not set.")

    monkeypatch.setattr(routes, "_graph_rag_service", lambda root: FakeGraph())
    monkeypatch.setattr(routes, "_text_rag_service", lambda: FakeTextRag())
    monkeypatch.setattr(
        deepseek_chat,
        "DeepSeekChatService",
        MissingKeyDeepSeek,
    )

    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={"question": "Tôi muốn hỏi về thuốc."},
    )

    assert response.status_code == 503
    detail = response.json()["detail"]
    steps = {step["key"] for step in detail["workflow_run"]["steps"]}
    assert {"chat_input", "text_search", "medicine_relations", "error"} <= steps
    run_directory = Path(detail["workflow_run"]["folder_path"])
    assert (run_directory / "text_search" / "results.json").is_file()


@pytest.mark.skip(reason="Image requests now require the staged confirmation flow.")
def test_medicine_chat_runs_image_pipeline_and_keeps_conflicting_matches(
    monkeypatch,
) -> None:
    calls: dict[str, object] = {}

    class FakeTextRag:
        def answer(self, question: str, medicine_name: str | None = None):
            return f"Text RAG for {medicine_name}", medicine_name or "", "source.csv"

    class FakeDeepSeek:
        model = "test-deepseek"

        def generate_from_context(
            self,
            question,
            context,
            history=None,
            additional_instruction=None,
            on_request=None,
        ):
            calls["context"] = context
            if on_request is not None:
                on_request({"model": self.model, "messages": []})
            return "Đã tra cứu thông tin thuốc."

    class FakeMedicinePipeline:
        @classmethod
        def from_root(cls, root):
            calls["root"] = root
            return cls()

        def run(self, image, image_id, workflow=None):
            calls["image"] = image
            calls["image_id"] = image_id
            calls["workflow"] = workflow
            if workflow is not None:
                workflow.write_json("yolo/detections.json", {"count": 2})
                workflow.add_step(
                    "yolo",
                    "YOLO — tìm và cắt vùng thuốc",
                    "completed",
                    "Phát hiện 2 vùng thuốc.",
                    [workflow.artifact("yolo/detections.json", "Xem dữ liệu phát hiện")],
                )
            return [
                SimpleNamespace(
                    detection=SimpleNamespace(
                        classification=SimpleNamespace(
                            label="hop",
                            confidence=0.9,
                            ocr_text="Cefpobiotic 200",
                        )
                    ),
                    ocr_text="Cefpobiotic 200",
                    image_rag=None,
                ),
                SimpleNamespace(
                    detection=SimpleNamespace(
                        classification=SimpleNamespace(
                            label="vien",
                            confidence=0.8,
                            ocr_text=None,
                        )
                    ),
                    ocr_text=None,
                    image_rag=SimpleNamespace(
                        candidates=[
                            SimpleNamespace(
                                medicine_name="Kremil-S",
                                similarity=0.91,
                            )
                        ],
                        status="match",
                        threshold=0.75,
                    ),
                ),
            ]

    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(IMREAD_COLOR=1, imdecode=lambda buffer, mode: "decoded-image"),
    )
    monkeypatch.setitem(
        sys.modules,
        "numpy",
        SimpleNamespace(
            ndarray=object,
            uint8=int,
            frombuffer=lambda content, dtype: content,
        ),
    )
    monkeypatch.setattr(routes, "_text_rag_service", lambda: FakeTextRag())
    monkeypatch.setattr(deepseek_chat, "DeepSeekChatService", FakeDeepSeek)
    monkeypatch.setattr(
        "app.services.medicine_pipeline.MedicinePipeline",
        FakeMedicinePipeline,
    )

    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={"question": "Tôi muốn hỏi về các thuốc này."},
        files={"image": ("medicines.png", b"image-bytes", "image/png")},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["image_status"] == "match"
    assert result["candidate_combinations"][0]["medicine_names"] == [
        "Cefpobiotic 200",
        "Kremil-S",
    ]
    assert result["candidate_combinations"][0]["conflict_warnings"]
    assert any("Xung đột thuốc có trong CSV" in warning for warning in result["graph_warnings"])
    assert any(step["key"] == "yolo" for step in result["workflow_run"]["steps"])
    assert calls["workflow"] is not None
    assert "Cefpobiotic 200" in calls["context"]
    assert "Kremil-S" in calls["context"]


@pytest.mark.skip(reason="Image requests now require the staged confirmation flow.")
def test_medicine_chat_does_not_use_below_threshold_candidate_as_identification(
    monkeypatch,
) -> None:
    calls = {}

    class FakeGraph:
        def context_for(self, medicine_names: list[str]) -> str:
            return "Graph RAG: chưa có quan hệ được ghi nhận."

        def support_relation(self, first: str, second: str):
            return None

        def conflict_relation(self, first: str, second: str):
            return None

    class FakeTextRag:
        def answer(self, question: str, medicine_name: str | None = None):
            raise AssertionError("Below-threshold candidates must not reach Text RAG.")

    class FakeDeepSeek:
        model = "test-deepseek"

        def generate_from_context(
            self,
            question,
            context,
            history=None,
            additional_instruction=None,
            on_request=None,
        ):
            calls["context"] = context
            if on_request is not None:
                on_request({"model": self.model, "messages": []})
            return "Ứng viên chưa chắc chắn."

    class FakeMedicinePipeline:
        @classmethod
        def from_root(cls, root):
            return cls()

        def run(self, image, image_id, workflow=None):
            if workflow is not None:
                workflow.write_json("yolo/detections.json", {"count": 1})
                workflow.add_step(
                    "yolo",
                    "YOLO — tìm và cắt vùng thuốc",
                    "completed",
                    "Phát hiện 1 vùng thuốc.",
                    [workflow.artifact("yolo/detections.json", "Xem dữ liệu phát hiện")],
                )
            return [
                SimpleNamespace(
                    detection=SimpleNamespace(
                        classification=SimpleNamespace(
                            label="vien",
                            confidence=0.8,
                        )
                    ),
                    ocr_text=None,
                    image_rag=SimpleNamespace(
                        status="unknown",
                        threshold=0.75,
                        candidates=[
                            SimpleNamespace(
                                medicine_name="Kremil-S",
                                similarity=0.42,
                            )
                        ],
                    ),
                )
            ]

    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(IMREAD_COLOR=1, imdecode=lambda buffer, mode: "decoded-image"),
    )
    monkeypatch.setitem(
        sys.modules,
        "numpy",
        SimpleNamespace(
            ndarray=object,
            uint8=int,
            frombuffer=lambda content, dtype: content,
        ),
    )
    monkeypatch.setattr(routes, "_graph_rag_service", lambda root: FakeGraph())
    monkeypatch.setattr(routes, "_text_rag_service", lambda: FakeTextRag())
    monkeypatch.setattr(deepseek_chat, "DeepSeekChatService", FakeDeepSeek)
    monkeypatch.setattr(
        "app.services.medicine_pipeline.MedicinePipeline",
        FakeMedicinePipeline,
    )

    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={"question": "Ảnh này là thuốc gì?"},
        files={"image": ("pill.png", b"image-bytes", "image/png")},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["image_status"] == "unknown"
    assert result["candidate_combinations"] == []
    assert result["predictions"][0]["top_k"][0]["medicine_name"] == "Kremil-S"
    assert any("độ tương đồng dưới ngưỡng" in warning for warning in result["graph_warnings"])
    assert "Kremil-S" not in calls["context"]


@pytest.mark.skip(reason="Image requests now require the staged confirmation flow.")
def test_medicine_chat_excludes_low_score_candidates_from_assistant_context(
    monkeypatch,
) -> None:
    calls = {"rag_names": []}

    class FakeGraph:
        def context_for(self, medicine_names: list[str]) -> str:
            return "Graph RAG: no relationship found."

        def support_relation(self, first: str, second: str):
            return None

        def conflict_relation(self, first: str, second: str):
            return None

    class FakeTextRag:
        def answer(self, question: str, medicine_name: str | None = None):
            calls["rag_names"].append(medicine_name)
            display_name = (
                "Agi-Neurin"
                if medicine_name == "Vien DauRang Agi-Neurin 019"
                else medicine_name or ""
            )
            source = "source.csv" if medicine_name == "Vien DauRang Agi-Neurin 019" else ""
            answer = (
                f"Local information for {display_name}."
                if source
                else "Không tìm thấy tài liệu phù hợp."
            )
            return answer, display_name, source

    class FakeDeepSeek:
        model = "test-deepseek"

        def generate_from_context(
            self,
            question,
            context,
            history=None,
            additional_instruction=None,
            on_request=None,
        ):
            calls["context"] = context
            calls["instruction"] = additional_instruction
            if on_request is not None:
                on_request({"model": self.model, "messages": []})
            return "Agi-Neurin là ứng viên phù hợp hơn."

    class FakeMedicinePipeline:
        @classmethod
        def from_root(cls, root):
            return cls()

        def run(self, image, image_id, workflow=None):
            return [
                SimpleNamespace(
                    detection=SimpleNamespace(
                        classification=SimpleNamespace(
                            label="vien",
                            confidence=0.9,
                        )
                    ),
                    ocr_text=None,
                    image_rag=SimpleNamespace(
                        status="match",
                        threshold=0.75,
                        candidates=[
                            SimpleNamespace(
                                medicine_name="Vien DauRang Agi-Neurin 019",
                                similarity=0.826,
                            ),
                            SimpleNamespace(
                                medicine_name="Vien DauRang Mexcold650 028",
                                similarity=0.801,
                            ),
                            SimpleNamespace(
                                medicine_name="NewArtisonicDanaph",
                                similarity=0.693,
                            ),
                        ],
                    ),
                )
            ]

    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(IMREAD_COLOR=1, imdecode=lambda buffer, mode: "decoded-image"),
    )
    monkeypatch.setitem(
        sys.modules,
        "numpy",
        SimpleNamespace(
            ndarray=object,
            uint8=int,
            frombuffer=lambda content, dtype: content,
        ),
    )
    monkeypatch.setattr(routes, "_graph_rag_service", lambda root: FakeGraph())
    monkeypatch.setattr(routes, "_text_rag_service", lambda: FakeTextRag())
    monkeypatch.setattr(deepseek_chat, "DeepSeekChatService", FakeDeepSeek)
    monkeypatch.setattr(
        "app.services.medicine_pipeline.MedicinePipeline",
        FakeMedicinePipeline,
    )

    response = TestClient(app).post(
        "/api/v1/medicine-chat",
        data={"question": "Thuốc này là gì?"},
        files={"image": ("pill.png", b"image-bytes", "image/png")},
    )

    assert response.status_code == 200
    result = response.json()
    assert {
        combination["medicine_names"][0]
        for combination in result["candidate_combinations"]
    } == {
        "Vien DauRang Agi-Neurin 019",
        "Vien DauRang Mexcold650 028",
    }
    assert [item["medicine_name"] for item in result["predictions"][0]["top_k"]] == [
        "Vien DauRang Agi-Neurin 019",
        "Vien DauRang Mexcold650 028",
        "NewArtisonicDanaph",
    ]
    assert calls["rag_names"] == [
        "Vien DauRang Agi-Neurin 019",
        "Vien DauRang Mexcold650 028",
    ]
    assert "Agi-Neurin" in calls["context"]
    assert "Vien DauRang Agi-Neurin 019" not in calls["context"]
    assert "Vien DauRang Mexcold650 028" not in calls["context"]
    assert "ứng viên từ ảnh chưa được xác nhận" in calls["context"]
    assert "NewArtisonicDanaph" not in calls["context"]
    assert "Image matches above threshold (unconfirmed candidates):" in calls["context"]
    assert '"medicine_name": "Agi-Neurin"' in calls["context"]
    assert '"similarity": 0.826' in calls["context"]
    assert '"threshold": 0.75' in calls["context"]
    assert "Do not say that all candidates are below threshold" in calls["instruction"]
    assert any(
        "một số ứng viên phụ dưới ngưỡng" in warning
        for warning in result["graph_warnings"]
    )


def test_workflow_artifact_endpoint_serves_inline_content(tmp_path, monkeypatch) -> None:
    artifact = tmp_path / "detections.json"
    artifact.write_text('{"count": 1}', encoding="utf-8")
    monkeypatch.setattr(
        routes,
        "resolve_workflow_artifact",
        lambda root, conversation_id, run_id, artifact_path: artifact,
    )

    response = TestClient(app).get(
        "/api/v1/workflow-runs/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/"
        "0123456789abcdef0123456789abcdef/files/yolo/detections.json"
    )

    assert response.status_code == 200
    assert response.json() == {"count": 1}
    assert response.headers["content-disposition"] == "inline"


def test_delete_workflow_outputs_clears_previous_chat_folders(monkeypatch) -> None:
    calls = []

    def clear_outputs(root):
        calls.append(root)
        return 2

    monkeypatch.setattr(routes, "clear_workflow_runs", clear_outputs)

    response = TestClient(app).delete("/api/v1/workflow-runs")

    assert response.status_code == 200
    assert response.json() == {"deleted_folders": 2}
    assert len(calls) == 1
