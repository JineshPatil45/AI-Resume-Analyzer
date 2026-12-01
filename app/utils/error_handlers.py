"""Centralized FastAPI exception handlers mapping domain errors to HTTP status codes."""

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.services.ai_analyzer import (
    AIConfigurationError,
    AIProviderError,
    AIProviderUnavailableError,
    AIResponseParseError,
)
from app.services.history_service import DatabaseOperationError
from app.services.nlp_processor import EmptyJobDescriptionError
from app.services.resume_parser import CorruptedFileError, EmptyResumeTextError
from app.utils.file_validator import (
    EmptyFileError,
    FileTooLargeError,
    UnsupportedFileError,
)


def _error_response(
    status_code: int,
    detail: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Create a consistent JSON error payload."""
    return JSONResponse(status_code=status_code, content={"detail": detail}, headers=headers)


def register_exception_handlers(app: FastAPI) -> None:
    """Register domain exception handlers on the FastAPI application."""

    @app.exception_handler(UnsupportedFileError)
    @app.exception_handler(CorruptedFileError)
    async def handle_bad_file(_: Request, exc: Exception) -> JSONResponse:
        return _error_response(status.HTTP_400_BAD_REQUEST, str(exc))

    @app.exception_handler(FileTooLargeError)
    async def handle_file_too_large(_: Request, exc: FileTooLargeError) -> JSONResponse:
        return _error_response(status.HTTP_413_CONTENT_TOO_LARGE, str(exc))

    @app.exception_handler(EmptyFileError)
    @app.exception_handler(EmptyResumeTextError)
    @app.exception_handler(EmptyJobDescriptionError)
    async def handle_unprocessable_input(_: Request, exc: Exception) -> JSONResponse:
        return _error_response(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc))

    @app.exception_handler(AIConfigurationError)
    async def handle_ai_config_error(_: Request, exc: AIConfigurationError) -> JSONResponse:
        return _error_response(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc))

    @app.exception_handler(AIProviderUnavailableError)
    async def handle_ai_unavailable(_: Request, exc: AIProviderUnavailableError) -> JSONResponse:
        return _error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            str(exc),
            headers={"Retry-After": "5"},
        )

    @app.exception_handler(AIProviderError)
    @app.exception_handler(AIResponseParseError)
    async def handle_ai_upstream_error(_: Request, exc: Exception) -> JSONResponse:
        return _error_response(status.HTTP_502_BAD_GATEWAY, str(exc))

    @app.exception_handler(DatabaseOperationError)
    async def handle_database_error(_: Request, exc: DatabaseOperationError) -> JSONResponse:
        return _error_response(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Database operation failed. Please try again later.",
        )
