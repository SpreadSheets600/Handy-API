from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.config import get_settings
from app.services.registry import build_provider_registry
from app.services.audio_ingest import AudioIngestService
from app.services.transcription_service import TranscriptionService
from app.storage.jobs import JobStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    providers = build_provider_registry(settings)
    jobs = JobStore(settings.output_dir / "jobs")
    audio_ingest = AudioIngestService(settings=settings)
    app.state.settings = settings
    app.state.transcription_service = TranscriptionService(
        settings=settings,
        providers=providers,
        jobs=jobs,
        audio_ingest=audio_ingest,
    )
    yield


app = FastAPI(title="Handy API", version="0.1.0", lifespan=lifespan)
app.include_router(router)

static_dir = Path(__file__).resolve().parent.parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(static_dir / "index.html")
