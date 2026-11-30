"""Unit tests for Phase 5 transparent candidate scoring engine."""

import pytest
from pydantic import ValidationError

from app.schemas.ai_schema import AIAnalysisResult, CategoryEvaluation, EquivalentSkillMatch
from app.schemas.nlp_schema import SkillComparisonResult
from app.schemas.scoring_schema import ScoringWeights
from app.services.ai_analyzer import MockAIAnalyzer
from app.services.nlp_processor import compare_resume_and_jd
from app.services.resume_parser import parse_resume_bytes
from app.services.scoring_engine import (
    DEFAULT_MATCH_DISCLAIMER,
    calculate_candidate_score,
    determine_match_tier,
)
from tests.test_parser import _build_pdf_bytes


def _make_ai_result(
    *,
    tech: int = 85,
    exp: int = 70,
    edu: int = 80,
    proj: int = 90,
    equivalents: list[EquivalentSkillMatch] | None = None,
) -> AIAnalysisResult:
    return AIAnalysisResult(
        matched_skills=["Python", "SQL"],
        missing_skills=["Docker"],
        equivalent_skills=equivalents or [],
        unverified_requirements=[],
        strengths=["Strong backend foundation."],
        experience_analysis="Relevant backend experience.",
        education_analysis="Relevant CS degree.",
        project_analysis="Built backend APIs.",
        ats_suggestions=["Use clear section headings."],
        recommendations=["Quantify project impact."],
        technical_skills_eval=CategoryEvaluation(
            score=tech, fit_level="strong", evidence=["Python", "SQL"], rationale="Solid skills."
        ),
        experience_eval=CategoryEvaluation(
            score=exp, fit_level="moderate", evidence=["Backend Intern"], rationale="Relevant intern work."
        ),
        education_eval=CategoryEvaluation(
            score=edu, fit_level="strong", evidence=["B.Tech CS"], rationale="Degree matches."
        ),
        project_eval=CategoryEvaluation(
            score=proj, fit_level="strong", evidence=["API project"], rationale="Strong project alignment."
        ),
    )


def test_scoring_weights_must_sum_to_one() -> None:
    default_weights = ScoringWeights()
    assert default_weights.technical_skills == 0.40
    assert default_weights.experience == 0.25
    assert default_weights.education == 0.15
    assert default_weights.projects == 0.20

    with pytest.raises(ValidationError, match="sum to 1.0"):
        ScoringWeights(technical_skills=0.5, experience=0.2, education=0.1, projects=0.1)


def test_calculate_candidate_score_roadmap_weighted_formula() -> None:
    ai_result = _make_ai_result(tech=85, exp=70, edu=80, proj=90)
    # Without NLP baseline, T falls back directly to technical_skills_eval.score (85).
    report = calculate_candidate_score(ai_result)

    # 0.40*85 + 0.25*70 + 0.15*80 + 0.20*90 = 34 + 17.5 + 12 + 18 = 81.5
    assert report.overall_score == 81.5
    assert report.match_tier == "Strong Match"
    assert report.disclaimer == DEFAULT_MATCH_DISCLAIMER

    contributions = {cat.category: cat.weighted_contribution for cat in report.categories}
    assert contributions == {
        "technical_skills": 34.0,
        "experience": 17.5,
        "education": 12.0,
        "projects": 18.0,
    }


def test_equivalent_skills_increase_technical_score() -> None:
    nlp = SkillComparisonResult(
        resume_skills=["Python", "SQL", "Flask"],
        jd_skills=["Python", "SQL", "FastAPI", "Docker"],
        matched_skills=["Python", "SQL"],
        missing_skills=["FastAPI", "Docker"],
        additional_skills=["Flask"],
        skill_match_percentage=50.0,
        keyword_similarity_percentage=45.0,
    )

    without_equiv = _make_ai_result(tech=60, equivalents=[])
    with_equiv = _make_ai_result(
        tech=60,
        equivalents=[
            EquivalentSkillMatch(
                jd_skill="FastAPI",
                candidate_skill="Flask",
                explanation="Transferable Python web framework.",
            )
        ],
    )

    score_without = calculate_candidate_score(without_equiv, nlp_comparison=nlp)
    score_with = calculate_candidate_score(with_equiv, nlp_comparison=nlp)

    tech_without = score_without.categories[0].score
    tech_with = score_with.categories[0].score

    # Exact: 2/4 = 50 -> 0.6*50 + 0.4*60 = 54.0
    assert tech_without == 54.0
    # Equivalent credit: (2 + 0.75)/4 = 68.75 -> 0.6*68.75 + 0.4*60 = 65.25
    assert tech_with == 65.25
    assert score_with.overall_score > score_without.overall_score
    assert score_with.equivalent_skills_credited == ["Flask (credited toward FastAPI)"]


def test_custom_weights_override_defaults() -> None:
    ai_result = _make_ai_result(tech=100, exp=50, edu=0, proj=50)
    custom = ScoringWeights(technical_skills=0.50, experience=0.30, education=0.0, projects=0.20)
    report = calculate_candidate_score(ai_result, weights=custom)

    # 0.5*100 + 0.3*50 + 0.0*0 + 0.2*50 = 50 + 15 + 0 + 10 = 75.0
    assert report.overall_score == 75.0
    assert report.match_tier == "Good Match"


def test_determine_match_tier_thresholds() -> None:
    assert determine_match_tier(85.0) == "Strong Match"
    assert determine_match_tier(70.0) == "Good Match"
    assert determine_match_tier(50.0) == "Partial Match"
    assert determine_match_tier(30.0) == "Low Match"


def test_end_to_end_pipeline_parser_nlp_mock_ai_and_scoring() -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "Rahul Sharma\nrahul@example.com\n\n"
            "Skills\nPython, FastAPI, SQL, PostgreSQL, Git\n\n"
            "Experience\nBackend Developer Intern at Acme Corp\n\n"
            "Projects\nAI Resume Analyzer built with FastAPI\n\n"
            "Education\nB.Tech Computer Science"
        ]
    )
    parsed = parse_resume_bytes("rahul.pdf", pdf_bytes)
    jd = "Looking for a Python developer with FastAPI, PostgreSQL, Docker, and AWS."
    nlp = compare_resume_and_jd(parsed.raw_text, jd)
    ai_result = MockAIAnalyzer().analyze(
        parsed.raw_text, jd, nlp_comparison=nlp, resume_sections=parsed.sections
    )
    report = calculate_candidate_score(ai_result, nlp_comparison=nlp)

    assert 0.0 <= report.overall_score <= 100.0
    assert len(report.categories) == 4
    assert report.categories[0].category == "technical_skills"
    assert report.disclaimer == DEFAULT_MATCH_DISCLAIMER
