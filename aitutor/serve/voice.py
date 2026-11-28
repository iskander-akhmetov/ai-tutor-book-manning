"""Optional voice input (ASR) and output (TTS) on local open models (Whisper and Piper).

Whisper (via ``faster-whisper``) transcribes spoken questions in English, Russian
and Kazakh. Piper TTS (or its CLI) synthesizes spoken answers offline from ONNX
voice models, including the ISSAI KazakhTTS voices (``kk_KZ-issai-high``).
``FakeASR`` and ``FakeTTS`` let tests and CPU-only notebooks exercise the full
voice path without audio hardware or model downloads.
"""
from __future__ import annotations

import io
import math
import re
import struct
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from ..multilingual.lang import detect_language

DEFAULT_PIPER_VOICES: dict[str, str] = {
    "en": "en_US-lessac-medium",
    "ru": "ru_RU-irina-medium",
    "kk": "kk_KZ-issai-high",
}

_CITATION_MARKER = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")


def strip_citations_for_speech(text: str) -> str:
    """Remove bracketed citation markers such as ``[1]`` or ``[2, 4]`` before TTS."""
    cleaned = _CITATION_MARKER.sub("", text)
    return re.sub(r"\s+([.,;!?])", r"\1", cleaned).strip()


def select_voice(lang: str | None, text: str = "", voices: dict[str, str] | None = None) -> tuple[str, str]:
    """Return ``(lang_code, piper_voice_name)`` for explicit or detected language."""
    table = {**DEFAULT_PIPER_VOICES, **(voices or {})}
    code = (lang or "").strip().lower()
    if code not in table:
        detected = detect_language(text) if text.strip() else "en"
        code = detected if detected in table else "en"
    return code, table[code]


def synthetic_wav(duration_s: float = 0.15, sample_rate: int = 16000, freq_hz: float = 440.0) -> bytes:
    """Build a tiny mono 16-bit PCM WAV byte string for tests and FakeTTS."""
    n_frames = max(1, int(duration_s * sample_rate))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = [
            int(8000 * math.sin(2 * math.pi * freq_hz * i / sample_rate))
            for i in range(n_frames)
        ]
        wf.writeframes(struct.pack(f"<{n_frames}h", *samples))
    return buf.getvalue()


@dataclass
class Transcript:
    text: str
    lang: str
    duration_ms: float = 0.0


@runtime_checkable
class SpeechRecognizer(Protocol):
    def transcribe(self, audio_bytes: bytes, *, lang: str | None = None) -> Transcript: ...


@runtime_checkable
class SpeechSynthesizer(Protocol):
    def synthesize(self, text: str, *, lang: str | None = None) -> tuple[bytes, str]: ...


class FakeASR:
    """Deterministic offline stand-in for Whisper ASR."""

    def __init__(self, default_text: str = "Why did Constantine found Constantinople?", default_lang: str = "en"):
        self.default_text = default_text
        self.default_lang = default_lang
        self.calls: list[tuple[int, str | None]] = []

    def transcribe(self, audio_bytes: bytes, *, lang: str | None = None) -> Transcript:
        if not audio_bytes:
            raise ValueError("empty audio payload")
        self.calls.append((len(audio_bytes), lang))
        # Allow tests to embed a UTF-8 marker line "TEXT:..." in fake audio bytes
        if audio_bytes.startswith(b"TEXT:"):
            text = audio_bytes[5:].decode("utf-8", errors="ignore").strip()
            detected = lang or detect_language(text)
            return Transcript(text=text, lang=detected if detected != "other" else "en", duration_ms=12.0)
        return Transcript(text=self.default_text, lang=lang or self.default_lang, duration_ms=15.0)


class FakeTTS:
    """Deterministic offline stand-in for Piper TTS returning a valid WAV header."""

    def __init__(self, voices: dict[str, str] | None = None):
        self.voices = voices
        self.calls: list[tuple[str, str, str]] = []

    def synthesize(self, text: str, *, lang: str | None = None) -> tuple[bytes, str]:
        spoken = strip_citations_for_speech(text)
        if not spoken:
            raise ValueError("nothing to speak after stripping markers")
        code, voice = select_voice(lang, spoken, self.voices)
        self.calls.append((spoken, code, voice))
        return synthetic_wav(duration_s=min(0.5, max(0.1, len(spoken) * 0.005))), voice


class WhisperASR:
    """Local Automatic Speech Recognition using ``faster-whisper`` (CTranslate2)."""

    def __init__(self, model_size: str = "base", *, device: str = "cpu", compute_type: str = "int8"):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            self._model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        return self._model

    def transcribe(self, audio_bytes: bytes, *, lang: str | None = None) -> Transcript:
        if not audio_bytes:
            raise ValueError("empty audio payload")
        model = self._load()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = Path(tmp.name)
        try:
            segments, info = model.transcribe(str(tmp_path), language=lang, beam_size=3)
            text = " ".join(s.text.strip() for s in segments).strip()
            detected = lang or getattr(info, "language", None) or "en"
            duration_ms = float(getattr(info, "duration", 0.0) or 0.0) * 1000
            return Transcript(text=text, lang=detected, duration_ms=round(duration_ms, 1))
        finally:
            tmp_path.unlink(missing_ok=True)


class PiperTTS:
    """Local neural Text-to-Speech via the ``piper`` executable and ONNX voice files."""

    def __init__(self, model_dir: str | Path = "models/piper", *, executable: str = "piper",
                 voices: dict[str, str] | None = None):
        self.model_dir = Path(model_dir)
        self.executable = executable
        self.voices = voices

    def synthesize(self, text: str, *, lang: str | None = None) -> tuple[bytes, str]:
        spoken = strip_citations_for_speech(text)
        if not spoken:
            raise ValueError("nothing to speak after stripping markers")
        code, voice = select_voice(lang, spoken, self.voices)
        onnx_path = self.model_dir / f"{voice}.onnx"
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            out_path = Path(tmp.name)
        try:
            proc = subprocess.run(
                [self.executable, "--model", str(onnx_path), "--output_file", str(out_path)],
                input=spoken.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0 or not out_path.exists():
                detail = proc.stderr.decode("utf-8", errors="ignore").strip() or f"exit {proc.returncode}"
                raise RuntimeError(f"piper failed for voice {voice}: {detail}")
            return out_path.read_bytes(), voice
        finally:
            out_path.unlink(missing_ok=True)
