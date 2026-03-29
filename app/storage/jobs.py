from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from app.models.schemas import JobRecord, JobStatus, StoredUpload, TranscriptionConfig, TranscriptionResult


class JobStore:
    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def create(
        self,
        job_id: str,
        model: str,
        request: TranscriptionConfig,
        upload: StoredUpload,
    ) -> JobRecord:
        now = datetime.now(UTC)
        record = JobRecord(
            job_id=job_id,
            status=JobStatus.pending,
            created_at=now,
            updated_at=now,
            model=model,
            request=request,
            upload=upload,
        )
        self.save(record)
        return record

    def save_result(
        self,
        job_id: str,
        model: str,
        request: TranscriptionConfig,
        upload: StoredUpload,
        result: TranscriptionResult,
    ) -> JobRecord:
        record = self.get(job_id)
        record.status = JobStatus.completed
        record.updated_at = datetime.now(UTC)
        record.model = model
        record.request = request
        record.upload = upload
        record.result = result
        record.error = None
        self.save(record)
        return record

    def mark_running(self, job_id: str) -> JobRecord:
        record = self.get(job_id)
        record.status = JobStatus.running
        record.updated_at = datetime.now(UTC)
        self.save(record)
        return record

    def mark_failed(self, job_id: str, error: str) -> JobRecord:
        record = self.get(job_id)
        record.status = JobStatus.failed
        record.updated_at = datetime.now(UTC)
        record.error = error
        self.save(record)
        return record

    def get(self, job_id: str) -> JobRecord:
        path = self._path_for(job_id)
        if not path.exists():
            raise FileNotFoundError(job_id)
        data = json.loads(path.read_text(encoding="utf-8"))
        return JobRecord.model_validate(data)

    def save(self, record: JobRecord) -> None:
        path = self._path_for(record.job_id)
        path.write_text(record.model_dump_json(indent=2), encoding="utf-8")

    def _path_for(self, job_id: str) -> Path:
        return self.base_dir / f"{job_id}.json"
