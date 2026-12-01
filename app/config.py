"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed settings loaded from `.env` and environment variables."""

    app_name: str = "AI Resume Analyzer"
    app_version: str = "0.1.0"
    app_env: str = "development"
    debug: bool = True

    # Google Gemini configuration
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_fallback_models: str = "gemini-2.5-flash-lite"
    gemini_max_retries: int = 2

    # Database configuration
    database_url: str = "sqlite:///./resume_analyzer.db"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def gemini_fallback_model_list(self) -> list[str]:
        """Parse comma-separated fallback Gemini model names."""
        return [m.strip() for m in self.gemini_fallback_models.split(",") if m.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
