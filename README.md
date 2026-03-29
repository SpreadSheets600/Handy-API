# Handy API

`Handy API` is a clean-room, API-first speech-to-text service inspired by separating model runtime concerns from product UI concerns.

It gives you:

- A reusable ASR model harness with pluggable backends
- A production-friendly FastAPI surface
- Optional API-key protection via `x-api-key`
- Sync and async transcription flows
- Persisted upload and job metadata
- A default backend for `nvidia/parakeet-tdt-0.6b-v3`
- Optional audio normalization through `ffmpeg`

## Endpoints

- `GET /health`
- `GET /v1/models`
- `POST /v1/transcriptions`
- `POST /v1/transcriptions/batch`
- `POST /v1/transcription-jobs`
- `GET /v1/transcription-jobs/{job_id}`
- `GET /v1/transcription-jobs/{job_id}/text`

## Quickstart

1. Create a virtualenv and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,parakeet]"
```

1. Copy env configuration:

```bash
cp .env.example .env
```

1. Run the API:

```bash
uvicorn app.main:app --reload
```

1. Open docs:

```text
http://127.0.0.1:8000/docs
```

If `API_KEY` is set in `.env`, send it in the `x-api-key` header.

## Parakeet Model Setup

This service is wired for `nvidia/parakeet-tdt-0.6b-v3` by default through NVIDIA NeMo. According to the official Hugging Face model card, the model supports automatic language detection across 25 European languages, timestamped transcription, and is intended for `.wav` and `.flac` mono 16kHz audio. Source: <https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3>

Set these if needed:

- `PARAKEET_MODEL_NAME`
- `FFMPEG_BINARY`
- `MAX_UPLOAD_SIZE_MB`

## API Example

```bash
curl -X POST http://127.0.0.1:8000/v1/transcriptions \
  -F "file=@/path/to/audio.wav" \
  -F "model=nvidia/parakeet-tdt-0.6b-v3" \
  -F "timestamps=true"
```

## Architecture

- `app/api`: HTTP routes and response handling
- `app/core`: app configuration and bootstrap
- `app/models`: request and response schemas
- `app/services`: model harness, providers, and audio ingestion
- `app/storage`: lightweight job persistence

To add a new backend, implement the provider interface and register it in the registry.
