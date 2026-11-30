"""Pydantic schemas for Phase 4 structured Generative AI resume analysis."""

from typing import Literal

from pydantic import BaseModel, Field

FitLevel = Literal["strong", "moderate", "partial", "weak", "not_mentioned"]


class EquivalentSkillMatch(BaseModel):
    """Maps a required JD skill to an equivalent technology found on the resume."""

    jd_skill: str
    candidate_skill: str
    explanation: str


class CategoryEvaluation(BaseModel):
    """Evidence-backed qualitative and rubric assessment for a scoring category."""

    score: int = Field(ge=0, le=100, description="Rubric score from 0 to 100.")
    fit_level: FitLevel
    evidence: list[str] = Field(
        default_factory=list,
        description="Direct facts or quotes from the resume supporting this rating.",
    )
    rationale: str


class AIAnalysisResult(BaseModel):
    """Structured resume-vs-JD analysis returned by the LLM provider."""

    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    equivalent_skills: list[EquivalentSkillMatch] = Field(default_factory=list)
    unverified_requirements: list[str] = Field(
        default_factory=list,
        description="JD requirements that are neither confirmed present nor explicitly absent (simply not mentioned).",
    )
    strengths: list[str] = Field(default_factory=list)
    experience_analysis: str
    education_analysis: str
    project_analysis: str
    ats_suggestions: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    technical_skills_eval: CategoryEvaluation
    experience_eval: CategoryEvaluation
    education_eval: CategoryEvaluation
    project_eval: CategoryEvaluation
