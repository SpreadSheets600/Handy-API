from __future__ import annotations

import json

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import PlainTextResponse

from app.models.schemas import (
    BatchTranscriptionResponse,
    JobCreateResponse,
    JobRecord,
    ModelInfo,
    TranscriptionConfig,
    TranscriptionResponse,
)
from app.services.transcription_service import TranscriptionService

router = APIRouter()


def get_transcription_service(request: Request) -> TranscriptionService:
    return request.app.state.transcription_service


def require_api_key(request: Request) -> None:
    expected = request.app.state.settings.api_key
    if not expected:
        return

    provided = request.headers.get("x-api-key")
    if provided != expected:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key.")


def get_base_url(request: Request) -> str:
    return str(request.base_url).rstrip("/")


def parse_transcription_config(
    model: str | None = Form(default=None),
    timestamps: bool = Form(default=False),
    language_hint: str | None = Form(default=None),
    batch_size: int | None = Form(default=None),
    metadata: str | None = Form(default=None),
) -> TranscriptionConfig:
    metadata_dict: dict[str, str] = {}
    if metadata:
        try:
            parsed = json.loads(metadata)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="`metadata` must be valid JSON.") from exc
        if not isinstance(parsed, dict):
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="`metadata` must be a JSON object.")
        metadata_dict = {str(key): str(value) for key, value in parsed.items()}

    return TranscriptionConfig(
        model=model,
        timestamps=timestamps,
        language_hint=language_hint,
        batch_size=batch_size,
        metadata=metadata_dict,
    )


@router.get("/health")
def health(service: TranscriptionService = Depends(get_transcription_service)) -> dict[str, object]:
    models = service.list_models()
    return {
        "status": "ok",
        "models": [model.model_dump() for model in models],
    }


@router.get("/v1/models", response_model=list[ModelInfo], dependencies=[Depends(require_api_key)])
def list_models(service: TranscriptionService = Depends(get_transcription_service)) -> list[ModelInfo]:
    return service.list_models()


@router.post("/v1/transcriptions", response_model=TranscriptionResponse, dependencies=[Depends(require_api_key)])
def transcribe(
    file: UploadFile = File(...),
    config: TranscriptionConfig = Depends(parse_transcription_config),
    service: TranscriptionService = Depends(get_transcription_service),
) -> TranscriptionResponse:
    return service.transcribe(upload=file, request=config)


@router.post("/v1/transcriptions/batch", response_model=BatchTranscriptionResponse, dependencies=[Depends(require_api_key)])
def transcribe_batch(
    files: list[UploadFile] = File(...),
    config: TranscriptionConfig = Depends(parse_transcription_config),
    service: TranscriptionService = Depends(get_transcription_service),
) -> BatchTranscriptionResponse:
    return service.transcribe_many(uploads=files, request=config)


@router.post("/v1/transcription-jobs", response_model=JobCreateResponse, status_code=202, dependencies=[Depends(require_api_key)])
def create_job(
    background_tasks: BackgroundTasks,
    base_url: str = Depends(get_base_url),
    file: UploadFile = File(...),
    config: TranscriptionConfig = Depends(parse_transcription_config),
    service: TranscriptionService = Depends(get_transcription_service),
) -> JobCreateResponse:
    created = service.create_job(upload=file, request=config, base_url=base_url)
    background_tasks.add_task(service.run_job, created.job_id, config)
    return created


@router.get("/v1/transcription-jobs/{job_id}", response_model=JobRecord, dependencies=[Depends(require_api_key)])
def get_job(job_id: str, service: TranscriptionService = Depends(get_transcription_service)) -> JobRecord:
    return service.get_job(job_id)


@router.get("/v1/transcription-jobs/{job_id}/text", response_class=PlainTextResponse, dependencies=[Depends(require_api_key)])
def get_job_text(job_id: str, service: TranscriptionService = Depends(get_transcription_service)) -> str:
    return service.get_job_text(job_id)
