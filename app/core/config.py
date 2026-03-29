from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = Field(default="Handy API", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    output_dir: Path = Field(default=Path("./output"), alias="OUTPUT_DIR")
    default_model: str = Field(default="nvidia/parakeet-tdt-0.6b-v3", alias="DEFAULT_MODEL")
    api_key: str | None = Field(default=None, alias="API_KEY")
    ffmpeg_binary: str = Field(default="ffmpeg", alias="FFMPEG_BINARY")
    max_upload_size_mb: int = Field(default=250, alias="MAX_UPLOAD_SIZE_MB")
    parakeet_model_name: str = Field(default="nvidia/parakeet-tdt-0.6b-v3", alias="PARAKEET_MODEL_NAME")


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    (settings.output_dir / "uploads").mkdir(parents=True, exist_ok=True)
    (settings.output_dir / "normalized").mkdir(parents=True, exist_ok=True)
    (settings.output_dir / "jobs").mkdir(parents=True, exist_ok=True)
    return settings
