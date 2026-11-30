"""Deterministic weighted candidate scoring engine combining NLP and AI evaluations."""

from __future__ import annotations

from app.schemas.ai_schema import AIAnalysisResult
from app.schemas.nlp_schema import SkillComparisonResult
from app.schemas.scoring_schema import (
    CategoryScoreBreakdown,
    MatchTier,
    ScoringResult,
    ScoringWeights,
)

DEFAULT_MATCH_DISCLAIMER = (
    "This score is a transparent job-description match indicator intended to support human review, "
    "not an automated hiring/rejection decision or a scientifically validated measure of candidate quality."
)

EQUIVALENT_SKILL_CREDIT = 0.75
NLP_WEIGHT_IN_TECHNICAL_SCORE = 0.60
AI_WEIGHT_IN_TECHNICAL_SCORE = 0.40


def _clamp_score(value: float) -> float:
    """Clamp numeric scores to [0.0, 100.0] and round to 2 decimal places."""
    return round(min(max(float(value), 0.0), 100.0), 2)


def determine_match_tier(overall_score: float) -> MatchTier:
    """Map an overall 0-100 match score into a human-readable review tier."""
    if overall_score >= 80.0:
        return "Strong Match"
    if overall_score >= 65.0:
        return "Good Match"
    if overall_score >= 45.0:
        return "Partial Match"
    return "Low Match"


def compute_technical_skills_score(
    nlp_comparison: SkillComparisonResult | None,
    ai_analysis: AIAnalysisResult,
) -> tuple[float, list[str], str]:
    """Compute technical skills score (T), crediting equivalent skills alongside NLP matches."""
    ai_tech_score = _clamp_score(ai_analysis.technical_skills_eval.score)
    equivalent_notes = [
        f"{item.candidate_skill} (credited toward {item.jd_skill})"
        for item in ai_analysis.equivalent_skills
    ]

    if nlp_comparison is None or not nlp_comparison.jd_skills:
        reason = (
            f"Scored {ai_tech_score}/100 from structured technical evaluation "
            "(no deterministic JD taxonomy skills were available to blend)."
        )
        if equivalent_notes:
            reason += f" Credited equivalent skills: {', '.join(equivalent_notes)}."
        return ai_tech_score, equivalent_notes, reason

    total_jd_skills = len(nlp_comparison.jd_skills)
    matched_count = len(nlp_comparison.matched_skills)

    # Credit missing JD taxonomy skills that the AI identified as covered by an equivalent technology.
    missing_lower = {skill.lower() for skill in nlp_comparison.missing_skills}
    credited_missing: set[str] = set()
    for eq in ai_analysis.equivalent_skills:
        jd_skill_lower = eq.jd_skill.strip().lower()
        if jd_skill_lower in missing_lower:
            credited_missing.add(jd_skill_lower)

    equivalent_credit = len(credited_missing) * EQUIVALENT_SKILL_CREDIT
    adjusted_nlp_score = _clamp_score(((matched_count + equivalent_credit) / total_jd_skills) * 100.0)

    blended_score = _clamp_score(
        NLP_WEIGHT_IN_TECHNICAL_SCORE * adjusted_nlp_score
        + AI_WEIGHT_IN_TECHNICAL_SCORE * ai_tech_score
    )

    explanation_parts = [
        f"Matched {matched_count}/{total_jd_skills} required taxonomy skills directly",
    ]
    if credited_missing:
        explanation_parts.append(
            f"plus {len(credited_missing)} equivalent-technology credit(s) "
            f"(adjusted NLP score: {adjusted_nlp_score}/100)"
        )
    explanation_parts.append(
        f"blended with holistic AI technical rubric ({ai_tech_score}/100): "
        f"{ai_analysis.technical_skills_eval.rationale}"
    )

    return blended_score, equivalent_notes, "; ".join(explanation_parts)


def calculate_candidate_score(
    ai_analysis: AIAnalysisResult,
    *,
    nlp_comparison: SkillComparisonResult | None = None,
    weights: ScoringWeights | None = None,
) -> ScoringResult:
    """Calculate the weighted candidate score: S = wT*T + wE*E + wQ*Q + wP*P."""
    active_weights = weights or ScoringWeights()

    tech_score, equivalent_notes, tech_explanation = compute_technical_skills_score(
        nlp_comparison=nlp_comparison,
        ai_analysis=ai_analysis,
    )
    exp_score = _clamp_score(ai_analysis.experience_eval.score)
    edu_score = _clamp_score(ai_analysis.education_eval.score)
    proj_score = _clamp_score(ai_analysis.project_eval.score)

    categories = [
        CategoryScoreBreakdown(
            category="technical_skills",
            label="Technical Skills Match",
            score=tech_score,
            weight=active_weights.technical_skills,
            weighted_contribution=round(tech_score * active_weights.technical_skills, 2),
            fit_level=ai_analysis.technical_skills_eval.fit_level,
            evidence=ai_analysis.technical_skills_eval.evidence,
            explanation=tech_explanation,
        ),
        CategoryScoreBreakdown(
            category="experience",
            label="Relevant Experience",
            score=exp_score,
            weight=active_weights.experience,
            weighted_contribution=round(exp_score * active_weights.experience, 2),
            fit_level=ai_analysis.experience_eval.fit_level,
            evidence=ai_analysis.experience_eval.evidence,
            explanation=ai_analysis.experience_eval.rationale,
        ),
        CategoryScoreBreakdown(
            category="education",
            label="Education Match",
            score=edu_score,
            weight=active_weights.education,
            weighted_contribution=round(edu_score * active_weights.education, 2),
            fit_level=ai_analysis.education_eval.fit_level,
            evidence=ai_analysis.education_eval.evidence,
            explanation=ai_analysis.education_eval.rationale,
        ),
        CategoryScoreBreakdown(
            category="projects",
            label="Project Relevance",
            score=proj_score,
            weight=active_weights.projects,
            weighted_contribution=round(proj_score * active_weights.projects, 2),
            fit_level=ai_analysis.project_eval.fit_level,
            evidence=ai_analysis.project_eval.evidence,
            explanation=ai_analysis.project_eval.rationale,
        ),
    ]

    overall_score = _clamp_score(sum(cat.weighted_contribution for cat in categories))

    return ScoringResult(
        overall_score=overall_score,
        match_tier=determine_match_tier(overall_score),
        weights=active_weights,
        categories=categories,
        equivalent_skills_credited=equivalent_notes,
        ats_compatibility_notes=ai_analysis.ats_suggestions,
        disclaimer=DEFAULT_MATCH_DISCLAIMER,
    )
