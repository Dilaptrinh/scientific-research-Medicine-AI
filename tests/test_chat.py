from fastapi.testclient import TestClient

from app.main import app


def test_chat_page_is_available() -> None:
    response = TestClient(app).get("/api/v1/chat")

    assert response.status_code == 200
    assert "Thuốc AI" in response.text
    assert '"/medicine-chat"' in response.text
    assert "clearImage" in response.text
    assert "Máy chủ trả lỗi" in response.text
    assert "localStorage" in response.text
    assert "restoreConversation" in response.text
    assert "Kiểm tra quy trình" not in response.text
    assert "Xem chi tiết kết quả" in response.text
    assert "renderWorkflowInspection" in response.text


def test_chat_can_send_text_without_an_image() -> None:
    page = TestClient(app).get("/").text
    ask_body = page[page.index("async function ask()"):]

    assert 'fetch(API + CHAT_ENDPOINT' in ask_body
    assert "if (!file && !LOCAL_MODE)" not in ask_body


def test_web_page_is_served_at_root() -> None:
    response = TestClient(app).get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Thuốc AI" in response.text


def test_local_chat_page_is_available() -> None:
    response = TestClient(app).get("/api/v1/local-chat")

    assert response.status_code == 200
    assert "Local RAG - không dùng LLM" in response.text
    assert 'const CHAT_ENDPOINT = "/local-rag-chat";' in response.text


def test_local_chat_accepts_text_without_upload() -> None:
    response = TestClient(app).post(
        "/api/v1/local-rag-chat",
        data={"question": "Spas-agi 60 dùng để làm gì?"},
    )

    assert response.status_code == 200
    assert response.json()["image_status"] == "not_run"


def test_gemini_rejects_non_image_upload() -> None:
    response = TestClient(app).post(
        "/api/v1/gemini/vision",
        data={"question": "thuốc gì"},
        files={"image": ("notes.txt", b"not-an-image", "text/plain")},
    )

    assert response.status_code == 415
