"""API endpoints for resume upload and text extraction."""

from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.connection import get_db
from app.schemas.resume_schema import ParsedResume, ResumeUploadResponse
from app.services.history_service import create_resume_record
from app.services.resume_parser import parse_resume_bytes

router = APIRouter(prefix="/api/resume", tags=["Resume"])


@router.post(
    "/extract",
    response_model=ParsedResume,
    summary="Extract text and sections from a resume",
    description="Upload a PDF or DOCX resume to validate the file and extract raw text plus detected sections.",
)
async def extract_resume(file: UploadFile = File(...)) -> ParsedResume:
    """Validate an uploaded PDF/DOCX file and return extracted text and sections."""
    content = await file.read()
    return parse_resume_bytes(filename=file.filename or "", content=content)


@router.post(
    "/upload",
    response_model=ResumeUploadResponse,
    summary="Upload, parse, and save a resume record",
    description="Validate and parse a PDF/DOCX resume and store its metadata (and text if configured) in SQLite.",
)
async def upload_resume(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ResumeUploadResponse:
    """Parse an uploaded resume and persist a `ResumeRecord` without storing raw binary files."""
    content = await file.read()
    parsed = parse_resume_bytes(filename=file.filename or "", content=content)
    record = create_resume_record(
        db,
        filename=parsed.filename,
        file_type=parsed.file_type,
        extracted_text=parsed.raw_text,
        store_extracted_text=settings.store_extracted_text,
    )
    return ResumeUploadResponse(
        id=record.id,
        filename=record.filename,
        file_type=parsed.file_type,
        uploaded_at=record.uploaded_at,
        parsed_resume=parsed,
    )
