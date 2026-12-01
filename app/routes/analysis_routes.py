"""API endpoints for analyzing resumes against job descriptions."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, UploadFile
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.connection import get_db
from app.schemas.analysis_schema import AnalysisResponse
from app.services.ai_analyzer import AIAnalyzer, get_ai_analyzer
from app.services.analysis_pipeline import run_file_analysis_pipeline
from app.services.history_service import create_analysis_record, create_resume_record

router = APIRouter(prefix="/api", tags=["Analysis"])


def get_ai_analyzer_override() -> AIAnalyzer | None:
    """Dependency hook allowing tests to inject a fake/mock `AIAnalyzer`."""
    return None


def _resolve_analyzer(
    *,
    use_mock_ai: bool,
    settings: Settings,
    override: AIAnalyzer | None,
) -> AIAnalyzer:
    if override is not None:
        return override
    return get_ai_analyzer(settings, force_mock=use_mock_ai)


def _persist_analysis(
    db: Session,
    response: AnalysisResponse,
    *,
    job_description: str,
    extracted_text: str,
) -> AnalysisResponse:
    """Save resume and analysis record to SQLite and attach DB metadata to response."""
    resume_record = create_resume_record(
        db,
        filename=response.filename or "resume",
        file_type=response.file_type or "pdf",
        extracted_text=extracted_text,
    )
    analysis_record = create_analysis_record(
        db,
        resume_id=resume_record.id,
        job_description=job_description,
        analysis_response=response,
    )
    return response.model_copy(
        update={
            "analysis_id": analysis_record.id,
            "resume_id": resume_record.id,
            "created_at": analysis_record.created_at,
        }
    )


@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    summary="Analyze an uploaded PDF or DOCX resume against a job description",
    responses={
        400: {"description": "Unsupported file type or corrupted PDF/DOCX file."},
        413: {"description": "Uploaded file exceeds maximum allowed size (5 MB)."},
        422: {"description": "Empty file, unreadable/scanned PDF, or empty job description."},
        502: {"description": "Upstream Gemini API error or invalid structured JSON response."},
        503: {
            "description": (
                "Gemini model temporarily unavailable due to high demand (503 UNAVAILABLE) "
                "after retries/fallback, or GEMINI_API_KEY is not configured."
            ),
            "content": {
                "application/json": {
                    "example": {
                        "detail": (
                            "Gemini is temporarily unavailable due to high demand after retrying "
                            "gemini-3.8-flash, gemini-3.8-flash-lite. Please try again in a few moments "
                            "or set use_mock_ai=true for offline testing."
                        )
                    }
                }
            },
        },
    },
)
async def analyze_resume_file(
    file: UploadFile = File(...),
    job_description: str = Form(..., description="Target job description text."),
    use_mock_ai: bool = Form(
        default=False,
        description="Set true to run with offline MockAIAnalyzer instead of Gemini.",
    ),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    analyzer_override: AIAnalyzer | None = Depends(get_ai_analyzer_override),
) -> AnalysisResponse:
    """Validate and parse an uploaded resume, run NLP + AI analysis, score, and save."""
    analyzer = _resolve_analyzer(
        use_mock_ai=use_mock_ai,
        settings=settings,
        override=analyzer_override,
    )
    content = await file.read()
    response = run_file_analysis_pipeline(
        filename=file.filename or "",
        file_bytes=content,
        job_description=job_description,
        ai_analyzer=analyzer,
    )
    if response.parsed_resume is not None:
        response = _persist_analysis(
            db,
            response,
            job_description=job_description,
            extracted_text=response.parsed_resume.raw_text,
        )
    return response
