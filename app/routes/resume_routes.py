"""API endpoints for resume upload."""

from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.schemas.resume_schema import ResumeUploadResponse
from app.services.history_service import create_resume_record
from app.services.resume_parser import parse_resume_bytes

router = APIRouter(prefix="/api/resume", tags=["Resume"])


@router.post(
    "/upload",
    response_model=ResumeUploadResponse,
    summary="Upload, parse, and save a resume record",
    description="Validate and parse a PDF/DOCX resume and store it in SQLite.",
)
async def upload_resume(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> ResumeUploadResponse:
    """Parse an uploaded resume and persist a `ResumeRecord`."""
    content = await file.read()
    parsed = parse_resume_bytes(filename=file.filename or "", content=content)
    record = create_resume_record(
        db,
        filename=parsed.filename,
        file_type=parsed.file_type,
        extracted_text=parsed.raw_text,
    )
    return ResumeUploadResponse(
        id=record.id,
        filename=record.filename,
        file_type=parsed.file_type,
        uploaded_at=record.uploaded_at,
        parsed_resume=parsed,
    )
