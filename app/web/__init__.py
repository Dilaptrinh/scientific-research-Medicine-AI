from pathlib import Path

from fastapi.responses import HTMLResponse


_WEB_DIR = Path(__file__).parent


def _read_web_file(relative_path: str) -> str:
    return (_WEB_DIR / relative_path).read_text(encoding="utf-8")


CHAT_PAGE = (
    _read_web_file("templates/chat.html")
    .replace(
        "<!-- CHAT_STYLES -->",
        "<style>" + _read_web_file("static/chat.css") + "</style>",
    )
    .replace(
        "<!-- CHAT_SCRIPT -->",
        "<script>" + _read_web_file("static/chat.js") + "</script>",
    )
)


def chat_page() -> HTMLResponse:
    return HTMLResponse(CHAT_PAGE)


LOCAL_CHAT_PAGE = CHAT_PAGE.replace(
    "<title>Hệ thống AI nhận dạng thuốc thông minh hỗ trợ tra cứu thông tin dược phẩm từ hình ảnh</title>",
    "<title>Nhận dạng thuốc - chế độ ngoại tuyến</title>",
).replace(
    "<small>Tra cứu thông tin dược phẩm từ hình ảnh</small>",
    "<small>Tra cứu thuốc ngoại tuyến</small>",
).replace(
    'const CHAT_ENDPOINT = "/medicine-chat";',
    'const CHAT_ENDPOINT = "/local-rag-chat";',
).replace(
    "Thông tin chỉ mang tính tham khảo. Hãy hỏi nhân viên y tế nếu cần tư vấn.",
    "Kết quả được tra cứu từ dữ liệu có sẵn trên máy.",
)


def local_chat_page() -> HTMLResponse:
    return HTMLResponse(LOCAL_CHAT_PAGE)
