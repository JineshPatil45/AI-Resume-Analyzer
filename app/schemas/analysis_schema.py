"""Pydantic schemas for FastAPI analysis and history endpoints."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from app.schemas.ai_schema import AIAnalysisResult
from app.schemas.nlp_schema import SkillComparisonResult
from app.schemas.resume_schema import ParsedResume
from app.schemas.scoring_schema import ScoringResult


class AnalysisResponse(BaseModel):
    """Full pipeline response combining parsing, NLP, Gemini analysis, and scoring."""

    analysis_id: int | None = None
    resume_id: int | None = None
    created_at: datetime | None = None
    filename: str | None = None
    file_type: Literal["pdf", "docx"] | None = None
    ai_mode: Literal["gemini", "mock"]
    parsed_resume: ParsedResume | None = None
    nlp_comparison: SkillComparisonResult
    ai_analysis: AIAnalysisResult
    scoring: ScoringResult


class AnalysisHistoryItem(BaseModel):
    """Compact summary item returned by `GET /api/history`."""

    id: int
    resume_id: int
    filename: str
    file_type: str
    ai_mode: str
    match_score: float
    match_tier: str
    matched_skills: list[str]
    missing_skills: list[str]
    created_at: datetime


class AnalysisHistoryResponse(BaseModel):
    """Paginated list of stored resume analyses."""

    total: int
    limit: int
    offset: int
    items: list[AnalysisHistoryItem]


class StoredAnalysisDetail(BaseModel):
    """Full stored analysis record returned by `GET /api/analysis/{id}`."""

    id: int
    resume_id: int
    filename: str
    file_type: str
    job_description: str
    ai_mode: str
    match_score: float
    match_tier: str
    matched_skills: list[str]
    missing_skills: list[str]
    strengths: list[str]
    recommendations: list[str]
    nlp_comparison: SkillComparisonResult
    ai_analysis: AIAnalysisResult
    scoring: ScoringResult
    created_at: datetime


class DeleteAnalysisResponse(BaseModel):
    """Confirmation payload returned when an analysis record is deleted."""

    deleted: bool
    analysis_id: int
