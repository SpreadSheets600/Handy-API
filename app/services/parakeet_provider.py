from __future__ import annotations

from pathlib import Path

from app.core.config import Settings
from app.models.schemas import (
    ModelInfo,
    TranscriptionConfig,
    TranscriptionTask,
    TranscriptSegment,
    TranscriptWord,
)
from app.services.providers import ASRProvider, ProviderTranscriptionOutput


class ParakeetTDTProvider(ASRProvider):
    name = "nvidia/parakeet-tdt-0.6b-v3"
    source_url = "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3"
    supported_languages = [
        "bg",
        "hr",
        "cs",
        "da",
        "nl",
        "en",
        "et",
        "fi",
        "fr",
        "de",
        "el",
        "hu",
        "it",
        "lv",
        "lt",
        "mt",
        "pl",
        "pt",
        "ro",
        "sk",
        "sl",
        "es",
        "sv",
        "ru",
        "uk",
    ]

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model = None

    def check_available(self) -> tuple[bool, str | None]:
        try:
            self._ensure_model(load=False)
        except Exception as exc:  # pragma: no cover - depends on local runtime
            return False, str(exc)
        return True, None

    def describe(self) -> ModelInfo:
        available, detail = self.check_available()
        return ModelInfo(
            id=self.name,
            available=available,
            default=self.settings.default_model == self.name,
            detail=detail,
            source_url=self.source_url,
            languages=self.supported_languages,
            task=TranscriptionTask.transcription,
        )

    def transcribe(
        self, audio_path: Path, request: TranscriptionConfig
    ) -> ProviderTranscriptionOutput:
        model = self._ensure_model(load=True)
        kwargs: dict[str, object] = {}
        if request.batch_size:
            kwargs["batch_size"] = request.batch_size
        if request.timestamps:
            kwargs["timestamps"] = True

        outputs = model.transcribe(audio=[str(audio_path)], **kwargs)
        if not outputs:
            raise RuntimeError("The model returned no transcription output.")

        if isinstance(outputs, tuple):
            outputs = outputs[0]
        if not isinstance(outputs, list) or not outputs:
            raise RuntimeError("Unexpected transcription response from the model.")

        hypothesis = outputs[0]
        text = getattr(hypothesis, "text", None) or str(hypothesis)
        timestamp_payload = None
        if request.timestamps:
            timestamp_payload = getattr(hypothesis, "timestamp", None) or getattr(
                hypothesis, "timestep", None
            )

        words = self._parse_words(timestamp_payload)
        segments = self._parse_segments(timestamp_payload)

        return ProviderTranscriptionOutput(
            model=self.name,
            text=text,
            language=request.language_hint,
            segments=segments,
            words=words,
        )

    def _ensure_model(self, load: bool):
        try:
            import nemo.collections.asr as nemo_asr
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "NeMo ASR is not installed. Install with `pip install -e '.[parakeet]'`."
            ) from exc

        if not load:
            return True

        if self._model is None:
            self._model = nemo_asr.models.ASRModel.from_pretrained(
                model_name=self.settings.parakeet_model_name
            )
        return self._model

    @staticmethod
    def _parse_words(timestamp_payload: object) -> list[TranscriptWord] | None:
        if not isinstance(timestamp_payload, dict):
            return None

        raw_words = timestamp_payload.get("word")
        if not isinstance(raw_words, list):
            return None

        words: list[TranscriptWord] = []
        for item in raw_words:
            if not isinstance(item, dict):
                continue
            token = item.get("word") or item.get("text")
            start = item.get("start")
            end = item.get("end")
            if token is None or start is None or end is None:
                continue
            words.append(
                TranscriptWord(word=str(token), start=float(start), end=float(end))
            )
        return words or None

    @staticmethod
    def _parse_segments(timestamp_payload: object) -> list[TranscriptSegment] | None:
        if not isinstance(timestamp_payload, dict):
            return None

        raw_segments = timestamp_payload.get("segment")
        if not isinstance(raw_segments, list):
            return None

        segments: list[TranscriptSegment] = []
        for item in raw_segments:
            if not isinstance(item, dict):
                continue
            text = item.get("segment") or item.get("text")
            start = item.get("start")
            end = item.get("end")
            if text is None or start is None or end is None:
                continue
            segments.append(
                TranscriptSegment(text=str(text), start=float(start), end=float(end))
            )
        return segments or None
