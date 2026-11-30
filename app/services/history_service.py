"""Database CRUD service for resumes and analysis history."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, joinedload

from app.models.analysis_model import AnalysisRecord
from app.models.resume_model import ResumeRecord
from app.schemas.analysis_schema import AnalysisResponse


class DatabaseOperationError(Exception):
    """Raised when a database read or write operation fails."""


def create_resume_record(
    db: Session,
    *,
    filename: str,
    file_type: str,
    extracted_text: str,
    store_extracted_text: bool = True,
) -> ResumeRecord:
    """Persist a resume record (omitting full text if privacy config disables storage)."""
    record = ResumeRecord(
        filename=filename,
        file_type=file_type,
        extracted_text=extracted_text if store_extracted_text else "",
    )
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
        return record
    except SQLAlchemyError as exc:
        db.rollback()
        raise DatabaseOperationError(f"Failed to save resume record: {exc}") from exc


def get_resume_record(db: Session, resume_id: int) -> ResumeRecord | None:
    """Fetch a resume record by primary key."""
    try:
        return db.get(ResumeRecord, resume_id)
    except SQLAlchemyError as exc:
        raise DatabaseOperationError(f"Failed to fetch resume record: {exc}") from exc


def create_analysis_record(
    db: Session,
    *,
    resume_id: int,
    job_description: str,
    analysis_response: AnalysisResponse,
) -> AnalysisRecord:
    """Persist an analysis result linked to an existing resume record."""
    report_payload = {
        "nlp_comparison": analysis_response.nlp_comparison.model_dump(mode="json"),
        "ai_analysis": analysis_response.ai_analysis.model_dump(mode="json"),
        "scoring": analysis_response.scoring.model_dump(mode="json"),
    }

    record = AnalysisRecord(
        resume_id=resume_id,
        job_description=job_description,
        ai_mode=analysis_response.ai_mode,
        match_score=analysis_response.scoring.overall_score,
        match_tier=analysis_response.scoring.match_tier,
        matched_skills=analysis_response.nlp_comparison.matched_skills,
        missing_skills=analysis_response.nlp_comparison.missing_skills,
        strengths=analysis_response.ai_analysis.strengths,
        recommendations=analysis_response.ai_analysis.recommendations,
        full_report=report_payload,
    )
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
        return record
    except SQLAlchemyError as exc:
        db.rollback()
        raise DatabaseOperationError(f"Failed to save analysis record: {exc}") from exc


def get_analysis_record(db: Session, analysis_id: int) -> AnalysisRecord | None:
    """Fetch a single analysis record with its parent resume eagerly loaded."""
    try:
        stmt = (
            select(AnalysisRecord)
            .options(joinedload(AnalysisRecord.resume))
            .where(AnalysisRecord.id == analysis_id)
        )
        return db.scalars(stmt).first()
    except SQLAlchemyError as exc:
        raise DatabaseOperationError(f"Failed to fetch analysis record: {exc}") from exc


def list_analysis_records(
    db: Session,
    *,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[AnalysisRecord], int]:
    """Return paginated analysis history (newest first) and total count."""
    try:
        total = db.scalar(select(func.count()).select_from(AnalysisRecord)) or 0
        stmt = (
            select(AnalysisRecord)
            .options(joinedload(AnalysisRecord.resume))
            .order_by(AnalysisRecord.created_at.desc(), AnalysisRecord.id.desc())
            .offset(offset)
            .limit(limit)
        )
        items = list(db.scalars(stmt).all())
        return items, total
    except SQLAlchemyError as exc:
        raise DatabaseOperationError(f"Failed to list analysis history: {exc}") from exc


def delete_analysis_record(db: Session, analysis_id: int) -> bool:
    """Delete an analysis record by ID; return False if not found."""
    try:
        record = db.get(AnalysisRecord, analysis_id)
        if record is None:
            return False
        db.delete(record)
        db.commit()
        return True
    except SQLAlchemyError as exc:
        db.rollback()
        raise DatabaseOperationError(f"Failed to delete analysis record: {exc}") from exc
