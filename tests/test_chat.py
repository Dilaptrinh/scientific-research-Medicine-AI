from fastapi.testclient import TestClient

from app.main import app


def test_chat_page_is_available() -> None:
    response = TestClient(app).get("/api/v1/chat")

    assert response.status_code == 200
    assert "Trợ lý thuốc" in response.text
    assert '"/medicine-chat"' in response.text
    assert "clearImage" in response.text
    assert "Máy chủ trả lỗi" in response.text
    assert "localStorage" in response.text
    assert "restoreConversation" in response.text
    assert "Kiểm tra quy trình" not in response.text
    assert "Xem các bước tra cứu" in response.text
    assert "renderWorkflowInspection" in response.text
    assert "const SHOW_WORKFLOW_DETAILS = true;" in response.text
    assert 'id="workflow-backdrop"' in response.text
    assert 'id="workflow-panel"' in response.text
    assert 'id="microphone-select"' in response.text
    assert 'id="find-microphones"' in response.text
    assert "Hiện danh sách" not in response.text
    assert "workflow.selected_groups" not in response.text
    assert 'link.target = "_blank"' not in response.text
    assert "Xác nhận các vùng YOLO đã cắt" not in response.text
    assert "Tra cứu thuốc cùng AI" not in response.text
    assert 'role="dialog"' in response.text
    assert 'aria-modal="true"' in response.text
    assert 'id="confirmation-backdrop"' in response.text
    assert 'id="sidebar"' not in response.text
    assert "class=\"sidebar\"" not in response.text
    assert "function focusQuestion()" in response.text
    assert "question.focus({ preventScroll: true })" in response.text
    assert ".message.user.has-image .bubble { width:100%; }" in response.text


def test_chat_can_send_text_without_an_image() -> None:
    page = TestClient(app).get("/").text
    ask_body = page[page.index("async function ask()"):]

    assert 'fetch(API + endpoint' in ask_body
    assert "if (!file && !LOCAL_MODE)" not in ask_body
    assert "WORKFLOW_START_ENDPOINT" in page
    assert "submitCropConfirmation" in page
    assert "submitMedicineConfirmation" in page
    assert page.count(
        'const action = confirmationFooter.querySelector(".confirmation-action");'
    ) == 2
    assert "Thoát và chat tiếp" in page
    assert 'postConfirmation("/medicine-workflow/cancel"' in page
    assert "setConfirmationLock(true)" in page
    assert "openConfirmationModal()" in page
    assert "closeConfirmationModal()" in page
    assert 'groupSelect.dataset.cropGroup = "true"' in page
    assert 'notMedicine.dataset.notMedicine = "true"' in page
    assert "Không phải thuốc" in page
    assert "notMedicine.checked ? null : Number(groupSelect.value)" in page
    assert "missingCropIds" in page
    assert "Bạn chưa chọn cho " in page
    assert 'const representativeUrl = (group.crop_urls || [])[0];' in page
    assert "confirmation-group-comparison" in page
    assert "grid-template-columns:repeat(2,minmax(0,1fr))" in page
    assert ".confirmation-none-candidate" in page
    assert 'noMatchRadio.value = "__none__";' in page
    assert 'candidate.image_urls' in page
    assert "hasRestorableConfirmation" in page
    assert "restoredConfirmation.crops.length > 0" in page
    image_response = ask_body.index('if (file) {\n        pendingConfirmation')
    panel_render = ask_body.index("renderConfirmationPanel(data);", image_response)
    unlock_chat = ask_body.index("setConfirmationLock(true);", image_response)
    assert panel_render < unlock_chat
    assert "pending.remove();" in ask_body[image_response:]
    assert "workflow.steps.some((step) => step && step.key === \"assistant\")" in page
    assert "workflowImageArtifacts(workflowStep(workflow, \"yolo\"))" in page
    assert "Từ ảnh ban đầu đến các nhóm ảnh bạn đã chọn" in page
    assert "So sánh với ảnh thuốc trong dữ liệu" in page
    assert "Trợ lý soạn câu trả lời dễ hiểu" in page
    assert "Xem ảnh đầu vào và các nhóm" in page
    assert "Xem ảnh so sánh" in page
    assert "await loadWorkflowJson(requestStep)" in page
    assert '"type_classification",' not in page[page.index("const visibleSteps"):page.index("visibleSteps.forEach")]


def test_web_page_is_served_at_root() -> None:
    response = TestClient(app).get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Trợ lý thuốc" in response.text


def test_local_chat_page_is_available() -> None:
    response = TestClient(app).get("/api/v1/local-chat")

    assert response.status_code == 200
    assert "Tra cứu thuốc ngoại tuyến" in response.text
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
