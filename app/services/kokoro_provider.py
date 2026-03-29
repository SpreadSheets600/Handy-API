from __future__ import annotations

import wave
from pathlib import Path

from app.core.config import Settings
from app.models.schemas import AudioFormat, SynthesizeRequest, VoiceInfo
from app.services.providers import ProviderSynthesisOutput, TTSProvider


class KokoroOnnxProvider(TTSProvider):
    name = "kokoro-onnx"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pipeline = None

    def check_available(self) -> tuple[bool, str | None]:
        try:
            self._ensure_pipeline()
        except (
            Exception
        ) as exc:  # pragma: no cover - availability depends on local artifacts
            return False, str(exc)
        return True, None

    def list_voices(self) -> list[VoiceInfo]:
        voices = [
            VoiceInfo(
                id="af_heart", provider=self.name, language="en", gender="female"
            ),
            VoiceInfo(
                id="af_bella", provider=self.name, language="en", gender="female"
            ),
            VoiceInfo(id="am_adam", provider=self.name, language="en", gender="male"),
            VoiceInfo(
                id="am_michael", provider=self.name, language="en", gender="male"
            ),
        ]
        return voices

    def synthesize(
        self, request: SynthesizeRequest, output_path: Path
    ) -> ProviderSynthesisOutput:
        pipeline = self._ensure_pipeline()
        voice = request.voice or "af_heart"
        speed = request.speed or 1.0

        result = pipeline.create(
            text=request.text,
            voice=voice,
            speed=speed,
        )

        audio = getattr(result, "audio", result)
        sample_rate = getattr(result, "sample_rate", request.sample_rate or 24000)
        pcm_bytes = self._normalize_audio_bytes(audio)
        self._write_wav(output_path, pcm_bytes, sample_rate)

        duration = len(pcm_bytes) / 2 / sample_rate if sample_rate else None
        return ProviderSynthesisOutput(
            provider=self.name,
            voice=voice,
            format=AudioFormat.wav,
            sample_rate=sample_rate,
            file_path=output_path,
            duration_seconds=duration,
        )

    def _ensure_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline

        try:
            from kokoro_onnx import Kokoro
        except ImportError as exc:  # pragma: no cover - depends on optional dependency
            raise RuntimeError(
                "kokoro-onnx is not installed. Install with `pip install -e '.[kokoro]'`."
            ) from exc

        kwargs = {}
        if self.settings.kokoro_model_path:
            kwargs["model_path"] = str(self.settings.kokoro_model_path)
        if self.settings.kokoro_voices_path:
            kwargs["voices_path"] = str(self.settings.kokoro_voices_path)

        self._pipeline = Kokoro(**kwargs)
        return self._pipeline

    @staticmethod
    def _normalize_audio_bytes(audio) -> bytes:
        if isinstance(audio, bytes):
            return audio

        if hasattr(audio, "tobytes"):
            return audio.tobytes()

        if isinstance(audio, list):
            import array

            if audio and isinstance(audio[0], float):
                clipped = [max(-1.0, min(1.0, value)) for value in audio]
                ints = [int(value * 32767) for value in clipped]
                return array.array("h", ints).tobytes()
            return array.array("h", audio).tobytes()

        raise RuntimeError("Unsupported Kokoro audio output format.")

    @staticmethod
    def _write_wav(path: Path, pcm_bytes: bytes, sample_rate: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            handle.writeframes(pcm_bytes)
