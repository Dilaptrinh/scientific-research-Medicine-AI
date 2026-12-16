from dataclasses import dataclass
from threading import Lock
from typing import Any, Literal


IntentName = Literal[
    "greeting",
    "medicine_list",
    "medicine_lookup",
    "general_chat",
]
MULTILINGUAL_EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
CONFIDENCE_THRESHOLD = 0.5

ROUTE_UTTERANCES: dict[str, list[str]] = {
    "greeting": [
        "Chào bạn.",
        "Xin chào, bạn là ai?",
        "Hi, bạn có thể giúp gì cho tôi?",
        "Bạn tên gì?",
        "Cảm ơn bạn nhé.",
    ],
    "medicine_list": [
        "Liệt kê thuốc trị tiêu chảy.",
        "Cho tôi danh sách thuốc có chỉ định giảm đau răng.",
        "Thuốc nào trong dữ liệu điều trị dị ứng?",
        "Kể tên các thuốc dùng cho đau đầu.",
        "Có những thuốc nào được ghi chỉ định trị cảm cúm?",
    ],
    "medicine_lookup": [
        "Glotadol 650 có công dụng gì?",
        "Thuốc này có tác dụng phụ nào?",
        "Mexcold 650 có dùng để giảm đau răng không?",
        "Thuốc trong ảnh lúc nãy có chống chỉ định gì?",
        "Tôi nhớ mua thuốc này để trị đau răng.",
        "Còn thuốc đó thì sao?",
        "Vậy viên thuốc vừa gửi ảnh dùng làm gì?",
        "Thuốc này có tương tác với thuốc khác không?",
        "Cho tôi biết hoạt chất và lưu ý khi dùng thuốc này.",
    ],
    "general_chat": [
        "Giải thích đoạn code Python này giúp tôi.",
        "Semantic Router hoạt động như thế nào?",
        "Cách phân biệt câu hỏi chat thường với câu cần tra dữ liệu?",
        "Giúp tôi viết một email ngắn.",
        "Hôm nay thời tiết thế nào?",
        "Kể cho tôi nghe một câu chuyện vui.",
    ],
}

_CALIBRATION_EXAMPLES: list[tuple[str, str | None]] = [
    ("Chào buổi sáng, bạn khỏe không?", "greeting"),
    ("Xin chào trợ lý.", "greeting"),
    ("Có thuốc nào trong dữ liệu dùng cho đau răng không?", "medicine_list"),
    ("Hãy liệt kê thuốc có chỉ định trị tiêu chảy.", "medicine_list"),
    ("Glotadol 650 có tác dụng phụ gì?", "medicine_lookup"),
    ("Thuốc vừa nhận diện trong ảnh dùng để làm gì?", "medicine_lookup"),
    ("Còn viên thuốc bạn vừa xem giúp tôi thì sao?", "medicine_lookup"),
    ("Bạn giải thích giúp tôi hàm Python này.", "general_chat"),
    ("Semantic router là gì vậy?", "general_chat"),
    ("Một cộng một bằng mấy?", None),
    ("Mở cửa sổ trình duyệt giúp tôi.", None),
    ("lalala blah blah", None),
]

_ROUTER: Any | None = None
_ROUTER_LOCK = Lock()


@dataclass(frozen=True)
class IntentDecision:
    name: IntentName | None
    confidence: float | None


class IntentRoutingError(RuntimeError):
    pass


def _build_router() -> Any:
    try:
        from semantic_router import IndexedRouter, Route
        from semantic_router.encoders import FastEmbedEncoder
    except ImportError as error:
        raise IntentRoutingError(
            'Semantic routing dependencies are missing. Install them with: '
            'pip install -e ".[routing]".'
        ) from error

    routes = [
        Route(name=name, utterances=utterances)
        for name, utterances in ROUTE_UTTERANCES.items()
    ]
    router = IndexedRouter(
        encoder=FastEmbedEncoder(name=MULTILINGUAL_EMBEDDING_MODEL),
        routes=routes,
        aggregation="max",
    )
    router.fit(
        X=[example for example, _ in _CALIBRATION_EXAMPLES],
        y=[intent for _, intent in _CALIBRATION_EXAMPLES],
    )
    router.confidence_threshold = CONFIDENCE_THRESHOLD
    return router


def _get_router() -> Any:
    global _ROUTER
    if _ROUTER is None:
        with _ROUTER_LOCK:
            if _ROUTER is None:
                try:
                    _ROUTER = _build_router()
                except (ImportError, OSError, RuntimeError, ValueError) as error:
                    if isinstance(error, IntentRoutingError):
                        raise
                    raise IntentRoutingError(
                        "Could not initialize the local semantic router. "
                        "Check the routing extra and model download/cache."
                    ) from error
    return _ROUTER


def classify_intent(text: str) -> IntentDecision:
    if not text.strip():
        return IntentDecision(name=None, confidence=None)
    try:
        choice = _get_router()(text)
    except IntentRoutingError:
        raise
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise IntentRoutingError(
            "The local semantic router could not classify this message."
        ) from error
    return IntentDecision(
        name=choice.name,
        confidence=choice.confidence,
    )
