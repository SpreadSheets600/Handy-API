from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException, UploadFile, status

from app.core.config import Settings
from app.models.schemas import StoredUpload


class AudioIngestService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def persist_upload(self, upload: UploadFile) -> StoredUpload:
        file_id = str(uuid4())
        source_path = self._source_path(file_id, upload.filename or "upload.bin")
        size_bytes = self._save_upload(upload, source_path)
        normalized_path = self._normalize_audio(source_path, file_id)
        return StoredUpload(
            original_filename=upload.filename or "upload.bin",
            content_type=upload.content_type,
            source_path=str(source_path.resolve()),
            normalized_path=str(normalized_path.resolve()) if normalized_path else None,
            size_bytes=size_bytes,
        )

    def _save_upload(self, upload: UploadFile, source_path: Path) -> int:
        source_path.parent.mkdir(parents=True, exist_ok=True)
        size_bytes = 0
        with source_path.open("wb") as handle:
            while True:
                chunk = upload.file.read(1024 * 1024)
                if not chunk:
                    break
                size_bytes += len(chunk)
                if size_bytes > self.settings.max_upload_size_mb * 1024 * 1024:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Upload exceeds {self.settings.max_upload_size_mb} MB.",
                    )
                handle.write(chunk)
        return size_bytes

    def _normalize_audio(self, source_path: Path, file_id: str) -> Path | None:
        normalized_path = self.settings.output_dir / "normalized" / f"{file_id}.wav"
        ffmpeg = shutil.which(self.settings.ffmpeg_binary)
        if ffmpeg is None:
            return None

        command = [
            ffmpeg,
            "-y",
            "-i",
            str(source_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            str(normalized_path),
        ]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            return None
        return normalized_path

    def preferred_input_path(self, upload: StoredUpload) -> Path:
        if upload.normalized_path:
            normalized = Path(upload.normalized_path)
            if normalized.exists():
                return normalized
        return Path(upload.source_path)

    def _source_path(self, file_id: str, filename: str) -> Path:
        suffix = Path(filename).suffix or ".bin"
        safe_suffix = suffix if len(suffix) <= 10 else ".bin"
        return self.settings.output_dir / "uploads" / f"{file_id}{safe_suffix}"
