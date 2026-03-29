from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.models.schemas import ModelInfo, TranscriptionConfig, TranscriptSegment, TranscriptWord, TranscriptionTask
from app.services.audio_ingest import AudioIngestService
from app.services.providers import ASRProvider, ProviderTranscriptionOutput
from app.services.transcription_service import TranscriptionService
from app.storage.jobs import JobStore


class FakeProvider(ASRProvider):
    name = "fake/parakeet"

    def check_available(self) -> tuple[bool, str | None]:
        return True, None

    def describe(self) -> ModelInfo:
        return ModelInfo(
            id=self.name,
            available=True,
            default=True,
            task=TranscriptionTask.transcription,
            languages=["en"],
        )

    def transcribe(self, audio_path: Path, request: TranscriptionConfig) -> ProviderTranscriptionOutput:
        return ProviderTranscriptionOutput(
            model=self.name,
            text="hello world",
            language="en",
            segments=[TranscriptSegment(start=0.0, end=1.0, text="hello world")],
            words=[TranscriptWord(start=0.0, end=0.5, word="hello"), TranscriptWord(start=0.5, end=1.0, word="world")],
            source_audio_path=audio_path,
        )


def build_test_app(tmp_path: Path) -> TestClient:
    settings = app.state.settings
    settings.output_dir = tmp_path
    (settings.output_dir / "uploads").mkdir(parents=True, exist_ok=True)
    (settings.output_dir / "normalized").mkdir(parents=True, exist_ok=True)
    (settings.output_dir / "jobs").mkdir(parents=True, exist_ok=True)
    settings.default_model = "fake/parakeet"
    settings.ffmpeg_binary = "ffmpeg-does-not-exist"
    app.state.transcription_service = TranscriptionService(
        settings=settings,
        providers={"fake/parakeet": FakeProvider()},
        jobs=JobStore(tmp_path / "jobs"),
        audio_ingest=AudioIngestService(settings=settings),
    )
    return TestClient(app)


def test_sync_transcription(tmp_path: Path) -> None:
    with TestClient(app) as startup_client:
        startup_client.get("/health")
        client = build_test_app(tmp_path)

        response = client.post(
            "/v1/transcriptions",
            files={"file": ("sample.wav", b"fake-audio", "audio/wav")},
            data={"model": "fake/parakeet", "timestamps": "true"},
        )

        assert response.status_code == 200
        payload = response.json()
        assert payload["result"]["model"] == "fake/parakeet"
        assert payload["result"]["text"] == "hello world"
        assert Path(payload["result"]["source_audio_path"]).exists()


def test_async_job(tmp_path: Path) -> None:
    with TestClient(app) as startup_client:
        startup_client.get("/health")
        client = build_test_app(tmp_path)

        create_response = client.post(
            "/v1/transcription-jobs",
            files={"file": ("sample.wav", b"fake-audio", "audio/wav")},
            data={"model": "fake/parakeet"},
        )

        assert create_response.status_code == 202
        job_id = create_response.json()["job_id"]

        status_response = client.get(f"/v1/transcription-jobs/{job_id}")
        assert status_response.status_code == 200
        assert status_response.json()["status"] == "completed"

        text_response = client.get(f"/v1/transcription-jobs/{job_id}/text")
        assert text_response.status_code == 200
        assert text_response.text == "hello world"


def test_batch_transcription(tmp_path: Path) -> None:
    with TestClient(app) as startup_client:
        startup_client.get("/health")
        client = build_test_app(tmp_path)

        response = client.post(
            "/v1/transcriptions/batch",
            files=[
                ("files", ("one.wav", b"fake-audio-1", "audio/wav")),
                ("files", ("two.wav", b"fake-audio-2", "audio/wav")),
            ],
            data={"model": "fake/parakeet"},
        )

        assert response.status_code == 200
        payload = response.json()
        assert len(payload["results"]) == 2
        assert payload["results"][0]["text"] == "hello world"
