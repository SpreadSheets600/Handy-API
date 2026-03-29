from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException, UploadFile, status

from app.core.config import Settings
from app.models.schemas import (
    BatchTranscriptionResponse,
    JobCreateResponse,
    JobRecord,
    ModelInfo,
    StoredUpload,
    TranscriptionConfig,
    TranscriptionResponse,
    TranscriptionResult,
)
from app.services.audio_ingest import AudioIngestService
from app.services.providers import ASRProvider
from app.storage.jobs import JobStore


class TranscriptionService:
    def __init__(
        self,
        settings: Settings,
        providers: dict[str, ASRProvider],
        jobs: JobStore,
        audio_ingest: AudioIngestService,
    ) -> None:
        self.settings = settings
        self.providers = providers
        self.jobs = jobs
        self.audio_ingest = audio_ingest

    def list_models(self) -> list[ModelInfo]:
        return [provider.describe() for provider in self.providers.values()]

    def transcribe(self, upload: UploadFile, request: TranscriptionConfig) -> TranscriptionResponse:
        model = self._resolve_provider(request.model)
        request_id = str(uuid4())
        stored_upload = self.audio_ingest.persist_upload(upload)
        result = self._transcribe_from_stored_upload(model, stored_upload, request)
        return TranscriptionResponse(
            request_id=request_id,
            created_at=datetime.now(UTC),
            result=result,
        )

    def transcribe_many(self, uploads: list[UploadFile], request: TranscriptionConfig) -> BatchTranscriptionResponse:
        model = self._resolve_provider(request.model)
        request_id = str(uuid4())
        results: list[TranscriptionResult] = []
        for upload in uploads:
            stored_upload = self.audio_ingest.persist_upload(upload)
            results.append(self._transcribe_from_stored_upload(model, stored_upload, request))
        return BatchTranscriptionResponse(
            request_id=request_id,
            created_at=datetime.now(UTC),
            results=results,
        )

    def create_job(self, upload: UploadFile, request: TranscriptionConfig, base_url: str) -> JobCreateResponse:
        model = self._resolve_provider(request.model)
        stored_upload = self.audio_ingest.persist_upload(upload)
        job_id = str(uuid4())
        self.jobs.create(job_id=job_id, model=model.name, request=request, upload=stored_upload)
        return JobCreateResponse(
            job_id=job_id,
            status=self.jobs.get(job_id).status,
            status_url=f"{base_url}/v1/transcription-jobs/{job_id}",
        )

    def run_job(self, job_id: str, request: TranscriptionConfig) -> JobRecord:
        job = self.get_job(job_id)
        model = self._resolve_provider(request.model or job.model)
        self.jobs.mark_running(job_id)
        try:
            result = self._transcribe_from_stored_upload(model, job.upload, request)
            return self.jobs.save_result(job_id, model.name, request, job.upload, result)
        except Exception as exc:
            return self.jobs.mark_failed(job_id, str(exc))

    def get_job(self, job_id: str) -> JobRecord:
        try:
            return self.jobs.get(job_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.") from exc

    def get_job_text(self, job_id: str) -> str:
        job = self.get_job(job_id)
        if not job.result:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Transcription is not ready for this job.")
        return job.result.text

    def _transcribe_from_stored_upload(
        self,
        provider: ASRProvider,
        stored_upload: StoredUpload,
        request: TranscriptionConfig,
    ) -> TranscriptionResult:
        audio_path = self.audio_ingest.preferred_input_path(stored_upload)
        output = provider.transcribe(audio_path=audio_path, request=request)
        return TranscriptionResult(
            model=output.model,
            text=output.text,
            language=output.language,
            segments=output.segments,
            words=output.words,
            source_audio_path=stored_upload.source_path,
            normalized_audio_path=stored_upload.normalized_path,
            duration_seconds=output.duration_seconds,
        )

    def _resolve_provider(self, model_name: str | None) -> ASRProvider:
        name = model_name or self.settings.default_model
        provider = self.providers.get(name)
        if provider is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown model `{name}`.")

        available, detail = provider.check_available()
        if not available:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=detail or f"Model `{name}` is unavailable.",
            )
        return provider
