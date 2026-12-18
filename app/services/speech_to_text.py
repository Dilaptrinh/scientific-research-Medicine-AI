import io
import os
import sys
from dataclasses import dataclass, is_dataclass
from threading import Lock
from pathlib import Path


MODEL_REPO = "g-group-ai-lab/gipformer1.5-68M-rnnt"
CAPITALIZATION_MODEL_REPO = "dragonSwing/vibert-capu"
CAPITALIZATION_MODEL_REVISION = "261c60f2c30b02455dfce21a43c3ef14fc26992c"
SAMPLE_RATE = 16000
MAX_AUDIO_SECONDS = 60
MIN_AUDIO_PEAK = 0.0005
MIN_AUDIO_RMS = 0.0001

_RECOGNIZER = None
_RECOGNIZER_LOCK = Lock()
_CAPITALIZER = None
_CAPITALIZER_LOCK = Lock()


def _load_recognizer():
    import sherpa_onnx
    from huggingface_hub import hf_hub_download

    model_paths = {
        "encoder": hf_hub_download(
            repo_id=MODEL_REPO,
            filename="encoder.int8.onnx",
        ),
        "decoder": hf_hub_download(
            repo_id=MODEL_REPO,
            filename="decoder.int8.onnx",
        ),
        "joiner": hf_hub_download(
            repo_id=MODEL_REPO,
            filename="joiner.int8.onnx",
        ),
        "tokens": hf_hub_download(
            repo_id=MODEL_REPO,
            filename="tokens.txt",
        ),
    }
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=model_paths["encoder"],
        decoder=model_paths["decoder"],
        joiner=model_paths["joiner"],
        tokens=model_paths["tokens"],
        num_threads=max(1, min(4, os.cpu_count() or 1)),
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
        decoding_method="modified_beam_search",
    )


def _load_capitalizer():
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    from huggingface_hub.errors import HfHubHTTPError

    local_model_directory = (
        Path(HF_HUB_CACHE)
        / "local-models"
        / "dragonSwing"
        / "vibert-capu"
        / CAPITALIZATION_MODEL_REVISION
    )
    try:
        model_directory = snapshot_download(
            repo_id=CAPITALIZATION_MODEL_REPO,
            revision=CAPITALIZATION_MODEL_REVISION,
            local_dir=local_model_directory,
        )
    except HfHubHTTPError as error:
        raise RuntimeError(
            "Không tải được model khôi phục chữ hoa và dấu câu từ Hugging Face."
        ) from error

    model_directory = os.path.abspath(model_directory)
    sys.path.insert(0, model_directory)
    try:
        from gec_model import GecBERTModel
        from modeling_seq2labels import Seq2LabelsOutput
    finally:
        sys.path.remove(model_directory)

    if not is_dataclass(Seq2LabelsOutput):
        dataclass(Seq2LabelsOutput)

    return GecBERTModel(
        vocab_path=os.path.join(model_directory, "vocabulary"),
        model_paths=model_directory,
        lowercase_tokens=True,
        split_chunk=True,
    )


def restore_capitalization(text: str) -> str:
    if not text.strip():
        return text

    global _CAPITALIZER
    with _CAPITALIZER_LOCK:
        if _CAPITALIZER is None:
            _CAPITALIZER = _load_capitalizer()
        predictions = _CAPITALIZER(text.casefold())

    if not isinstance(predictions, list) or not predictions:
        raise RuntimeError("Model không trả về văn bản đã chỉnh cách viết.")
    restored = predictions[0].strip()
    if not restored:
        raise RuntimeError("Model trả về văn bản trống sau khi chỉnh cách viết.")
    return restored


def transcribe_audio(audio_bytes: bytes) -> str:
    import numpy as np
    import soundfile as sf

    try:
        samples, sample_rate = sf.read(
            io.BytesIO(audio_bytes),
            dtype="float32",
            always_2d=True,
        )
    except (RuntimeError, ValueError) as error:
        raise ValueError("Không đọc được bản ghi âm WAV.") from error

    if not samples.size:
        raise ValueError("Bản ghi âm đang trống.")
    if sample_rate < 8000 or sample_rate > 96000:
        raise ValueError("Tần số âm thanh không được hỗ trợ.")
    if samples.shape[0] / sample_rate > MAX_AUDIO_SECONDS:
        raise ValueError("Bản ghi âm không được dài quá 60 giây.")

    mono_samples = samples.mean(axis=1, dtype=np.float32)
    if not np.isfinite(mono_samples).all():
        raise ValueError("Bản ghi âm không hợp lệ.")

    peak = float(np.max(np.abs(mono_samples)))
    rms = float(np.sqrt(np.mean(np.square(mono_samples), dtype=np.float64)))
    if peak < MIN_AUDIO_PEAK or rms < MIN_AUDIO_RMS:
        raise ValueError(
            "Mình chưa nghe thấy giọng nói rõ. Hãy kiểm tra micro và thử nói gần micro hơn."
        )
    if peak < 0.1:
        gain = min(8.0, 0.1 / peak)
        mono_samples = np.clip(mono_samples * gain, -1.0, 1.0)

    global _RECOGNIZER
    with _RECOGNIZER_LOCK:
        if _RECOGNIZER is None:
            _RECOGNIZER = _load_recognizer()
        stream = _RECOGNIZER.create_stream()
        stream.accept_waveform(sample_rate, mono_samples)
        _RECOGNIZER.decode_streams([stream])
        transcript = stream.result.text.strip()

    return restore_capitalization(transcript)
