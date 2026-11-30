"""Pydantic schemas for Phase 3 NLP skill extraction and job-description matching."""

from pydantic import BaseModel, Field


class ExtractedSkills(BaseModel):
    """Canonical skills extracted from a single document."""

    skills: list[str] = Field(default_factory=list)
    by_category: dict[str, list[str]] = Field(default_factory=dict)


class SkillComparisonResult(BaseModel):
    """Deterministic NLP comparison between a resume and a job description."""

    resume_skills: list[str] = Field(default_factory=list)
    jd_skills: list[str] = Field(default_factory=list)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    additional_skills: list[str] = Field(default_factory=list)
    matched_by_category: dict[str, list[str]] = Field(default_factory=dict)
    missing_by_category: dict[str, list[str]] = Field(default_factory=dict)
    skill_match_percentage: float = Field(ge=0.0, le=100.0)
    keyword_similarity_percentage: float = Field(ge=0.0, le=100.0)
    resume_top_keywords: list[str] = Field(default_factory=list)
    jd_top_keywords: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
