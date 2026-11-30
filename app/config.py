"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed settings loaded from `.env` and environment variables."""

    app_name: str = "AI Resume Analyzer"
    app_version: str = "0.1.0"
    app_env: str = "development"
    debug: bool = True

    # Phase 4: Google Gemini configuration
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # Phase 7: Database configuration
    database_url: str = "sqlite:///./resume_analyzer.db"
    store_extracted_text: bool = True

    # Comma-separated list of allowed CORS origins
    cors_origins: str = "http://localhost:4200,http://localhost:8501"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
