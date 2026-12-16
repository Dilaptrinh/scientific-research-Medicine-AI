import json

import pytest

from app.services import deepseek_chat


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return None

    def read(self) -> bytes:
        return self._body


def test_deepseek_chat_uses_flash_without_thinking_and_maps_history(monkeypatch) -> None:
    captured: dict[str, object] = {}
    observed_requests: list[dict[str, object]] = []

    def fake_urlopen(http_request, timeout):
        captured["url"] = http_request.full_url
        captured["authorization"] = http_request.get_header("Authorization")
        captured["timeout"] = timeout
        captured["payload"] = json.loads(http_request.data)
        return FakeResponse({
            "choices": [{"message": {"content": "Đã tra cứu."}}],
        })

    monkeypatch.setattr(deepseek_chat.request, "urlopen", fake_urlopen)
    service = deepseek_chat.DeepSeekChatService(api_key="test-key")

    answer = service.generate_from_context(
        "Thuốc A có tương tác với thuốc B không?",
        "Graph RAG ghi nhận xung đột.",
        history=[
            {"role": "user", "parts": [{"text": "Tôi đang dùng thuốc A."}]},
            {"role": "model", "parts": [{"text": "Bạn dùng hàm lượng nào?"}]},
        ],
        on_request=observed_requests.append,
    )

    payload = captured["payload"]
    assert answer == "Đã tra cứu."
    assert observed_requests == [payload]
    assert "test-key" not in json.dumps(observed_requests[0])
    assert captured["url"] == "https://api.deepseek.com/chat/completions"
    assert captured["authorization"] == "Bearer test-key"
    assert payload["model"] == "deepseek-flash"
    assert payload["thinking"] == {"type": "disabled"}
    assert payload["max_tokens"] == 2048
    system_text = payload["messages"][0]["content"]
    assert "người dùng phổ thông" in system_text
    assert "Không nhắc tên phần mềm" in system_text
    assert "Không liệt kê thuốc chỉ vì triệu chứng xuất hiện trong mục tác dụng phụ" in system_text
    assert [message["role"] for message in payload["messages"]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]


def test_deepseek_general_chat_sends_question_without_rag_context(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_urlopen(http_request, timeout):
        captured["payload"] = json.loads(http_request.data)
        return FakeResponse({
            "choices": [{"message": {"content": "Đây là câu trả lời trò chuyện."}}],
        })

    monkeypatch.setattr(deepseek_chat.request, "urlopen", fake_urlopen)
    service = deepseek_chat.DeepSeekChatService(api_key="test-key")

    answer = service.generate_general_response(
        "Semantic Router là gì?",
        history=[
            {"role": "user", "parts": [{"text": "Tôi muốn tìm hiểu."}]},
        ],
    )

    payload = captured["payload"]
    assert answer == "Đây là câu trả lời trò chuyện."
    assert len(payload["messages"]) == 3
    assert "trợ lý trò chuyện hữu ích" in payload["messages"][0]["content"]
    assert "Kết quả từ các hệ thống RAG local" not in payload["messages"][-1]["content"]
    assert payload["messages"][-1]["content"] == (
        "Câu hỏi của người dùng: Semantic Router là gì?"
    )


def test_deepseek_chat_requires_a_local_api_key(monkeypatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        deepseek_chat.DeepSeekChatService()
