import io
import os
from threading import Lock


MODEL_REPO = "g-group-ai-lab/gipformer1.5-68M-rnnt"
SAMPLE_RATE = 16000
MAX_AUDIO_SECONDS = 60
MIN_AUDIO_PEAK = 0.0005
MIN_AUDIO_RMS = 0.0001

_RECOGNIZER = None
_RECOGNIZER_LOCK = Lock()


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
        return stream.result.text.strip()
