"""Pydantic schemas for Phase 5 transparent candidate scoring."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas.ai_schema import FitLevel

MatchTier = Literal["Strong Match", "Good Match", "Partial Match", "Low Match"]
ScoreCategoryKey = Literal["technical_skills", "experience", "education", "projects"]


class ScoringWeights(BaseModel):
    """Configurable category weights that must sum to 1.0."""

    technical_skills: float = Field(default=0.40, ge=0.0, le=1.0)
    experience: float = Field(default=0.25, ge=0.0, le=1.0)
    education: float = Field(default=0.15, ge=0.0, le=1.0)
    projects: float = Field(default=0.20, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_weights_sum_to_one(self) -> "ScoringWeights":
        """Ensure category weights sum to 1.0 within floating-point tolerance."""
        total = self.technical_skills + self.experience + self.education + self.projects
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Scoring weights must sum to 1.0 (got {total:.4f}).")
        return self


class CategoryScoreBreakdown(BaseModel):
    """Detailed score, weight contribution, and evidence for a single category."""

    category: ScoreCategoryKey
    label: str
    score: float = Field(ge=0.0, le=100.0)
    weight: float = Field(ge=0.0, le=1.0)
    weighted_contribution: float = Field(ge=0.0, le=100.0)
    fit_level: FitLevel
    evidence: list[str] = Field(default_factory=list)
    explanation: str


class ScoringResult(BaseModel):
    """Complete weighted match score report with explanations and human-review disclaimer."""

    overall_score: float = Field(ge=0.0, le=100.0)
    match_tier: MatchTier
    weights: ScoringWeights
    categories: list[CategoryScoreBreakdown]
    equivalent_skills_credited: list[str] = Field(default_factory=list)
    ats_compatibility_notes: list[str] = Field(default_factory=list)
    disclaimer: str
