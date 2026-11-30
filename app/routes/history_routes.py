"""API endpoints for retrieving and deleting stored resume analysis history."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.schemas.ai_schema import AIAnalysisResult
from app.schemas.analysis_schema import (
    AnalysisHistoryItem,
    AnalysisHistoryResponse,
    DeleteAnalysisResponse,
    StoredAnalysisDetail,
)
from app.schemas.nlp_schema import SkillComparisonResult
from app.schemas.scoring_schema import ScoringResult
from app.services.history_service import (
    delete_analysis_record,
    get_analysis_record,
    list_analysis_records,
)

router = APIRouter(prefix="/api", tags=["History"])


@router.get(
    "/history",
    response_model=AnalysisHistoryResponse,
    summary="List past resume analyses",
)
def get_analysis_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> AnalysisHistoryResponse:
    """Return paginated analysis history ordered newest first."""
    records, total = list_analysis_records(db, limit=limit, offset=offset)
    items = [
        AnalysisHistoryItem(
            id=record.id,
            resume_id=record.resume_id,
            filename=record.resume.filename if record.resume else "unknown",
            file_type=record.resume.file_type if record.resume else "unknown",
            ai_mode=record.ai_mode,
            match_score=record.match_score,
            match_tier=record.match_tier,
            matched_skills=record.matched_skills,
            missing_skills=record.missing_skills,
            created_at=record.created_at,
        )
        for record in records
    ]
    return AnalysisHistoryResponse(total=total, limit=limit, offset=offset, items=items)


@router.get(
    "/analysis/{analysis_id}",
    response_model=StoredAnalysisDetail,
    summary="Retrieve a stored analysis by ID",
)
def get_analysis_by_id(
    analysis_id: int,
    db: Session = Depends(get_db),
) -> StoredAnalysisDetail:
    """Return the full stored analysis report for a specific analysis ID."""
    record = get_analysis_record(db, analysis_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis with id {analysis_id} was not found.",
        )

    report = record.full_report
    return StoredAnalysisDetail(
        id=record.id,
        resume_id=record.resume_id,
        filename=record.resume.filename if record.resume else "unknown",
        file_type=record.resume.file_type if record.resume else "unknown",
        job_description=record.job_description,
        ai_mode=record.ai_mode,
        match_score=record.match_score,
        match_tier=record.match_tier,
        matched_skills=record.matched_skills,
        missing_skills=record.missing_skills,
        strengths=record.strengths,
        recommendations=record.recommendations,
        nlp_comparison=SkillComparisonResult.model_validate(report["nlp_comparison"]),
        ai_analysis=AIAnalysisResult.model_validate(report["ai_analysis"]),
        scoring=ScoringResult.model_validate(report["scoring"]),
        created_at=record.created_at,
    )


@router.delete(
    "/analysis/{analysis_id}",
    response_model=DeleteAnalysisResponse,
    summary="Delete a stored analysis record",
)
def delete_analysis_by_id(
    analysis_id: int,
    db: Session = Depends(get_db),
) -> DeleteAnalysisResponse:
    """Delete a stored analysis record by ID for privacy and data management."""
    deleted = delete_analysis_record(db, analysis_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis with id {analysis_id} was not found.",
        )
    return DeleteAnalysisResponse(deleted=True, analysis_id=analysis_id)
