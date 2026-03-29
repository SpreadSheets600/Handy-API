from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from app.models.schemas import ModelInfo, TranscriptSegment, TranscriptWord, TranscriptionConfig


@dataclass
class ProviderTranscriptionOutput:
    model: str
    text: str
    language: str | None = None
    segments: list[TranscriptSegment] | None = None
    words: list[TranscriptWord] | None = None
    duration_seconds: float | None = None
    source_audio_path: Path | None = None
    normalized_audio_path: Path | None = None


class ASRProvider(ABC):
    name: str

    @abstractmethod
    def check_available(self) -> tuple[bool, str | None]:
        raise NotImplementedError

    @abstractmethod
    def describe(self) -> ModelInfo:
        raise NotImplementedError

    @abstractmethod
    def transcribe(self, audio_path: Path, request: TranscriptionConfig) -> ProviderTranscriptionOutput:
        raise NotImplementedError
