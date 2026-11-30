"""Unit tests for Phase 3 NLP preprocessing, skill extraction, and JD matching."""

import pytest

from app.services.nlp_processor import (
    EmptyJobDescriptionError,
    compare_resume_and_jd,
    compute_tfidf_similarity,
    extract_keywords,
    extract_skills,
    tokenize,
)
from app.services.resume_parser import parse_resume_bytes
from tests.test_parser import _build_pdf_bytes


def test_tokenize_removes_stopwords_and_keeps_tech_tokens() -> None:
    tokens = tokenize("Strong experience in building REST APIs with Python, FastAPI, and CI/CD.")
    assert "python" in tokens
    assert "fastapi" in tokens
    assert "ci/cd" in tokens
    assert "and" not in tokens
    assert "experience" not in tokens


def test_extract_skills_handles_aliases_and_categories() -> None:
    text = (
        "Worked on RESTful services using Postgres, GCP, JS, TS, "
        "sklearn, and GitHub Actions with automated testing."
    )
    extracted = extract_skills(text)

    assert "REST API" in extracted.skills
    assert "PostgreSQL" in extracted.skills
    assert "Google Cloud" in extracted.skills
    assert "JavaScript" in extracted.skills
    assert "TypeScript" in extracted.skills
    assert "Scikit-learn" in extracted.skills
    assert "GitHub Actions" in extracted.skills
    assert "Unit Testing" in extracted.skills

    assert "PostgreSQL" in extracted.by_category["database"]
    assert "Google Cloud" in extracted.by_category["cloud"]


def test_extract_skills_avoids_false_positives_on_short_tokens() -> None:
    prose = (
        "Great communication skills, ready to go to market, strong reporting abilities, "
        "and worked on C++ backend systems."
    )
    extracted = extract_skills(prose)

    assert "C++" in extracted.skills
    assert "C" not in extracted.skills
    assert "Go" not in extracted.skills
    assert "R" not in extracted.skills


def test_extract_skills_matches_uppercase_c_and_go_when_explicit() -> None:
    text = "Systems programming in C, Go, and R for statistical modeling."
    extracted = extract_skills(text)
    assert "C" in extracted.skills
    assert "Go" in extracted.skills
    assert "R" in extracted.skills


def test_compare_resume_and_jd_roadmap_example() -> None:
    resume = "Skills: Python, SQL, Django, HTML, CSS"
    jd = "Required: Python, FastAPI, SQL, Docker, AWS"

    result = compare_resume_and_jd(resume, jd)

    assert set(result.matched_skills) == {"Python", "SQL"}
    assert set(result.missing_skills) == {"FastAPI", "Docker", "AWS"}
    assert set(result.additional_skills) == {"Django", "HTML", "CSS"}
    assert result.skill_match_percentage == 40.0
    assert result.warnings == []


def test_compare_resume_and_jd_handles_empty_inputs_and_no_jd_skills() -> None:
    with pytest.raises(EmptyJobDescriptionError):
        compare_resume_and_jd("Python developer", "   ")

    with pytest.raises(ValueError, match="Resume text cannot be empty"):
        compare_resume_and_jd("", "Python developer")

    no_skills_result = compare_resume_and_jd(
        "Python and SQL developer",
        "Looking for someone enthusiastic and punctual for daily coordination.",
    )
    assert no_skills_result.skill_match_percentage == 0.0
    assert len(no_skills_result.warnings) == 1


def test_tfidf_similarity_scores_relevant_resume_higher() -> None:
    jd = "Seeking a Python Backend Developer experienced in FastAPI, PostgreSQL, REST APIs, and Docker."
    relevant_resume = (
        "Python Backend Developer with 2 years building FastAPI microservices, "
        "REST APIs, PostgreSQL schemas, and Docker containers."
    )
    unrelated_resume = (
        "Pastry Chef managing bakery inventory, cake decoration, kitchen hygiene, and vendor orders."
    )

    relevant_score = compute_tfidf_similarity(relevant_resume, jd)
    unrelated_score = compute_tfidf_similarity(unrelated_resume, jd)

    assert relevant_score > unrelated_score
    assert relevant_score > 30.0


def test_extract_keywords_returns_most_common_terms() -> None:
    keywords = extract_keywords("Python FastAPI Python Docker Python SQL FastAPI", top_n=2)
    assert keywords == ["python", "fastapi"]


def test_phase2_parser_integrates_cleanly_with_phase3_nlp() -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "Rahul Sharma\nSkills\nPython, SQL, FastAPI, Git\n"
            "Projects\nBuilt RESTful APIs with PostgreSQL."
        ]
    )
    parsed = parse_resume_bytes("rahul.pdf", pdf_bytes)
    comparison = compare_resume_and_jd(
        parsed.raw_text,
        "Hiring Python developer with FastAPI, PostgreSQL, Docker, and AWS.",
    )

    assert set(comparison.matched_skills) == {"Python", "FastAPI", "PostgreSQL"}
    assert set(comparison.missing_skills) == {"Docker", "AWS"}
    assert comparison.skill_match_percentage == 60.0
