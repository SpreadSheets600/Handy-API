from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field, HttpUrl


class JobStatus(str, Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"


class TranscriptionTask(str, Enum):
    transcription = "transcription"


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str


class TranscriptWord(BaseModel):
    start: float
    end: float
    word: str


class TranscriptionConfig(BaseModel):
    model: str | None = None
    timestamps: bool = False
    language_hint: str | None = None
    batch_size: int | None = Field(default=None, ge=1, le=128)
    metadata: dict[str, str] = Field(default_factory=dict)


class ModelInfo(BaseModel):
    id: str
    task: TranscriptionTask = TranscriptionTask.transcription
    available: bool
    default: bool = False
    detail: str | None = None
    source_url: HttpUrl | None = None
    languages: list[str] = Field(default_factory=list)


class StoredUpload(BaseModel):
    original_filename: str
    content_type: str | None = None
    source_path: str
    normalized_path: str | None = None
    size_bytes: int


class TranscriptionResult(BaseModel):
    model: str
    text: str
    language: str | None = None
    segments: list[TranscriptSegment] | None = None
    words: list[TranscriptWord] | None = None
    source_audio_path: str
    normalized_audio_path: str | None = None
    duration_seconds: float | None = None


class TranscriptionResponse(BaseModel):
    request_id: str
    created_at: datetime
    result: TranscriptionResult


class BatchTranscriptionResponse(BaseModel):
    request_id: str
    created_at: datetime
    results: list[TranscriptionResult]


class JobCreateResponse(BaseModel):
    job_id: str
    status: JobStatus
    status_url: str


class JobRecord(BaseModel):
    job_id: str
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    model: str
    request: TranscriptionConfig
    upload: StoredUpload
    result: TranscriptionResult | None = None
    error: str | None = None
