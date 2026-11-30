"""API endpoints for analyzing resumes against job descriptions."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.connection import get_db
from app.schemas.analysis_schema import (
    AnalysisResponse,
    StoredResumeAnalysisRequest,
    TextAnalysisRequest,
)
from app.schemas.resume_schema import ParsedResume
from app.schemas.scoring_schema import ScoringWeights
from app.services.ai_analyzer import AIAnalyzer, get_ai_analyzer
from app.services.analysis_pipeline import (
    run_file_analysis_pipeline,
    run_text_analysis_pipeline,
)
from app.services.history_service import (
    create_analysis_record,
    create_resume_record,
    get_resume_record,
)
from app.services.resume_parser import extract_sections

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


def _build_weights(
    technical_weight: float | None,
    experience_weight: float | None,
    education_weight: float | None,
    projects_weight: float | None,
) -> ScoringWeights | None:
    """Construct validated `ScoringWeights` when any form weight override is provided."""
    provided = [technical_weight, experience_weight, education_weight, projects_weight]
    if all(value is None for value in provided):
        return None

    defaults = ScoringWeights()
    try:
        return ScoringWeights(
            technical_skills=defaults.technical_skills if technical_weight is None else technical_weight,
            experience=defaults.experience if experience_weight is None else experience_weight,
            education=defaults.education if education_weight is None else education_weight,
            projects=defaults.projects if projects_weight is None else projects_weight,
        )
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


def _persist_analysis(
    db: Session,
    settings: Settings,
    response: AnalysisResponse,
    *,
    job_description: str,
    extracted_text: str,
    existing_resume_id: int | None = None,
) -> AnalysisResponse:
    """Save resume (if new) and analysis record to SQLite and attach DB metadata to response."""
    if existing_resume_id is None:
        resume_record = create_resume_record(
            db,
            filename=response.filename or "pasted_resume.txt",
            file_type=response.file_type or "text",
            extracted_text=extracted_text,
            store_extracted_text=settings.store_extracted_text,
        )
        resume_id = resume_record.id
    else:
        resume_id = existing_resume_id

    analysis_record = create_analysis_record(
        db,
        resume_id=resume_id,
        job_description=job_description,
        analysis_response=response,
    )
    return response.model_copy(
        update={
            "analysis_id": analysis_record.id,
            "resume_id": resume_id,
            "created_at": analysis_record.created_at,
        }
    )


@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    summary="Analyze an uploaded PDF or DOCX resume against a job description",
)
async def analyze_resume_file(
    file: UploadFile = File(...),
    job_description: str = Form(..., description="Target job description text."),
    use_mock_ai: bool = Form(
        default=False,
        description="Set true to run with offline MockAIAnalyzer instead of Gemini.",
    ),
    save_result: bool = Form(
        default=True,
        description="Persist resume metadata and analysis report to SQLite.",
    ),
    technical_weight: float | None = Form(default=None, ge=0.0, le=1.0),
    experience_weight: float | None = Form(default=None, ge=0.0, le=1.0),
    education_weight: float | None = Form(default=None, ge=0.0, le=1.0),
    projects_weight: float | None = Form(default=None, ge=0.0, le=1.0),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    analyzer_override: AIAnalyzer | None = Depends(get_ai_analyzer_override),
) -> AnalysisResponse:
    """Validate and parse an uploaded resume, run NLP + AI analysis, score, and optionally save."""
    weights = _build_weights(
        technical_weight=technical_weight,
        experience_weight=experience_weight,
        education_weight=education_weight,
        projects_weight=projects_weight,
    )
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
        weights=weights,
    )
    if save_result and response.parsed_resume is not None:
        response = _persist_analysis(
            db,
            settings,
            response,
            job_description=job_description,
            extracted_text=response.parsed_resume.raw_text,
        )
    return response


@router.post(
    "/analyze/text",
    response_model=AnalysisResponse,
    summary="Analyze plain resume text against a job description",
)
def analyze_resume_text(
    payload: TextAnalysisRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    analyzer_override: AIAnalyzer | None = Depends(get_ai_analyzer_override),
) -> AnalysisResponse:
    """Run NLP matching, Gemini analysis, and weighted scoring directly on plain text."""
    analyzer = _resolve_analyzer(
        use_mock_ai=payload.use_mock_ai,
        settings=settings,
        override=analyzer_override,
    )
    response = run_text_analysis_pipeline(
        payload.resume_text,
        payload.job_description,
        ai_analyzer=analyzer,
        weights=payload.weights,
    )
    if payload.save_result:
        response = _persist_analysis(
            db,
            settings,
            response,
            job_description=payload.job_description,
            extracted_text=payload.resume_text,
        )
    return response


@router.post(
    "/analyze/by-resume/{resume_id}",
    response_model=AnalysisResponse,
    summary="Analyze a previously uploaded resume by ID",
)
def analyze_stored_resume(
    resume_id: int,
    payload: StoredResumeAnalysisRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    analyzer_override: AIAnalyzer | None = Depends(get_ai_analyzer_override),
) -> AnalysisResponse:
    """Run analysis against an already-uploaded resume record in the database."""
    resume_record = get_resume_record(db, resume_id)
    if resume_record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Resume with id {resume_id} was not found.",
        )
    if not resume_record.extracted_text.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Stored resume does not contain extracted text (disabled by privacy configuration).",
        )

    analyzer = _resolve_analyzer(
        use_mock_ai=payload.use_mock_ai,
        settings=settings,
        override=analyzer_override,
    )
    file_type = resume_record.file_type if resume_record.file_type in {"pdf", "docx"} else None
    parsed_stub = (
        ParsedResume(
            filename=resume_record.filename,
            file_type=file_type,
            raw_text=resume_record.extracted_text,
            sections=extract_sections(resume_record.extracted_text),
            char_count=len(resume_record.extracted_text),
            word_count=len(resume_record.extracted_text.split()),
        )
        if file_type is not None
        else None
    )

    response = run_text_analysis_pipeline(
        resume_record.extracted_text,
        payload.job_description,
        ai_analyzer=analyzer,
        weights=payload.weights,
        parsed_resume=parsed_stub,
    )
    if payload.save_result:
        response = _persist_analysis(
            db,
            settings,
            response,
            job_description=payload.job_description,
            extracted_text=resume_record.extracted_text,
            existing_resume_id=resume_record.id,
        )
    return response
