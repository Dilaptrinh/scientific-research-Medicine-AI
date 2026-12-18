import io
import wave

import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.main import app


def test_restore_capitalization_formats_gipformer_transcript(monkeypatch) -> None:
    from app.services import speech_to_text

    class FakeCapitalizer:
        def __call__(self, text: str) -> list[str]:
            assert text == "mexcold 650 có dùng khi sốt không"
            return ["Mexcold 650 có dùng khi sốt không?"]

    monkeypatch.setattr(speech_to_text, "_CAPITALIZER", FakeCapitalizer())

    assert speech_to_text.restore_capitalization(
        "MEXCOLD 650 CÓ DÙNG KHI SỐT KHÔNG"
    ) == "Mexcold 650 có dùng khi sốt không?"


def test_speech_to_text_returns_transcript(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.services.speech_to_text.transcribe_audio",
        lambda audio_bytes: "Tôi muốn hỏi về thuốc này",
    )

    response = TestClient(app).post(
        "/api/v1/speech-to-text",
        files={"audio": ("question.wav", b"wav-data", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.json() == {"text": "Tôi muốn hỏi về thuốc này"}


def test_speech_to_text_rejects_non_wav_upload() -> None:
    response = TestClient(app).post(
        "/api/v1/speech-to-text",
        files={"audio": ("question.webm", b"audio-data", "audio/webm")},
    )

    assert response.status_code == 415


def test_speech_to_text_reports_silence_as_actionable_error(monkeypatch) -> None:
    def reject_silence(_audio_bytes: bytes) -> str:
        raise ValueError(
            "Mình chưa nghe thấy giọng nói rõ. Hãy kiểm tra micro và thử nói gần micro hơn."
        )

    monkeypatch.setattr(
        "app.services.speech_to_text.transcribe_audio",
        reject_silence,
    )
    response = TestClient(app).post(
        "/api/v1/speech-to-text",
        files={"audio": ("question.wav", b"wav-data", "audio/wav")},
    )

    assert response.status_code == 422
    assert "kiểm tra micro" in response.json()["detail"]


def test_speech_to_text_rejects_oversized_upload(monkeypatch) -> None:
    monkeypatch.setattr(routes, "MAX_SPEECH_AUDIO_BYTES", 4)

    response = TestClient(app).post(
        "/api/v1/speech-to-text",
        files={"audio": ("question.wav", b"12345", "audio/wav")},
    )

    assert response.status_code == 413


def test_home_page_uses_research_title_and_removes_start_card() -> None:
    response = TestClient(app).get("/")

    assert response.status_code == 200
    assert (
        "<title>Hệ thống AI nhận dạng thuốc thông minh hỗ trợ tra cứu "
        "thông tin dược phẩm từ hình ảnh</title>"
    ) in response.text
    assert "Hỗ trợ tra cứu thông tin dược phẩm từ hình ảnh." in response.text
    assert 'id="voice"' in response.text
    assert 'id="microphone-select"' in response.text
    assert 'id="find-microphones"' in response.text
    assert "welcome-card" not in response.text


def test_speech_to_text_rejects_silence_without_running_model(monkeypatch) -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("soundfile")
    from app.services import speech_to_text

    monkeypatch.setattr(
        speech_to_text,
        "_load_recognizer",
        lambda: pytest.fail("Silent audio must be rejected before model loading."),
    )
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as silent_wav:
        silent_wav.setnchannels(1)
        silent_wav.setsampwidth(2)
        silent_wav.setframerate(16000)
        silent_wav.writeframes(b"\x00\x00" * 8000)

    with pytest.raises(ValueError, match="chưa nghe thấy giọng nói rõ"):
        speech_to_text.transcribe_audio(buffer.getvalue())
