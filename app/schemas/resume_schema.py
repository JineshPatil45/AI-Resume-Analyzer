"""Pydantic schemas for parsed resume output and stored resume uploads."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ResumeSections(BaseModel):
    """Structured resume sections detected from extracted plain text."""

    personal_details: str = ""
    summary: str = ""
    education: str = ""
    skills: str = ""
    experience: str = ""
    projects: str = ""
    certifications: str = ""
    other: str = ""


class ParsedResume(BaseModel):
    """Complete result returned by the resume parser service."""

    filename: str
    file_type: Literal["pdf", "docx"]
    page_count: int | None = None
    raw_text: str
    sections: ResumeSections
    char_count: int
    word_count: int
    warnings: list[str] = Field(default_factory=list)


class ResumeUploadResponse(BaseModel):
    """Response returned when an uploaded resume is parsed and saved to the database."""

    id: int
    filename: str
    file_type: Literal["pdf", "docx"]
    uploaded_at: datetime
    parsed_resume: ParsedResume
