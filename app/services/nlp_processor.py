"""Deterministic NLP service for skill extraction and job-description matching."""

from __future__ import annotations

import re

from app.schemas.nlp_schema import ExtractedSkills, SkillComparisonResult
from app.utils.skills_taxonomy import SKILL_CATEGORY_MAP, SKILLS_TAXONOMY, SkillDefinition


class EmptyJobDescriptionError(ValueError):
    """Raised when the provided job description text is empty or whitespace."""


def _compile_alias_pattern(alias: str, *, case_sensitive: bool) -> re.Pattern[str]:
    """Compile a token-boundary-safe regex for a skill alias (handling symbols like +, #, .)."""
    escaped = re.escape(alias)
    prefix = r"(?<![A-Za-z0-9_.])" if alias.startswith(".") else r"(?<![A-Za-z0-9_])"
    suffix = r"(?![A-Za-z0-9_+#])(?!\.[A-Za-z0-9])"
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(f"{prefix}{escaped}{suffix}", flags)


def _compile_skill_patterns() -> list[tuple[SkillDefinition, tuple[re.Pattern[str], ...]]]:
    """Precompile regex patterns for every skill in the taxonomy."""
    compiled: list[tuple[SkillDefinition, tuple[re.Pattern[str], ...]]] = []
    for entry in SKILLS_TAXONOMY:
        patterns = [
            _compile_alias_pattern(alias, case_sensitive=False)
            for alias in entry.aliases
        ] + [
            _compile_alias_pattern(alias, case_sensitive=True)
            for alias in entry.case_sensitive_aliases
        ]
        compiled.append((entry, tuple(patterns)))
    return compiled


_COMPILED_SKILL_PATTERNS = _compile_skill_patterns()


def extract_skills(text: str) -> ExtractedSkills:
    """Extract canonical technical skills and category groupings from text."""
    if not text or not text.strip():
        return ExtractedSkills()

    matched_skills: list[str] = []
    by_category: dict[str, list[str]] = {}

    for entry, patterns in _COMPILED_SKILL_PATTERNS:
        if any(pattern.search(text) for pattern in patterns):
            matched_skills.append(entry.canonical)
            by_category.setdefault(entry.category, []).append(entry.canonical)

    return ExtractedSkills(skills=matched_skills, by_category=by_category)


def _group_skills_by_category(skills: list[str]) -> dict[str, list[str]]:
    """Group canonical skill names into their taxonomy categories."""
    grouped: dict[str, list[str]] = {}
    for skill in skills:
        category = SKILL_CATEGORY_MAP.get(skill, "other")
        grouped.setdefault(category, []).append(skill)
    return grouped


def compare_resume_and_jd(resume_text: str, job_description: str) -> SkillComparisonResult:
    """Compare resume text against a job description without using Generative AI."""
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")
    if not job_description or not job_description.strip():
        raise EmptyJobDescriptionError("Job description cannot be empty.")

    resume_extracted = extract_skills(resume_text)
    jd_extracted = extract_skills(job_description)

    resume_set = set(resume_extracted.skills)
    jd_set = set(jd_extracted.skills)

    matched = [s for s in jd_extracted.skills if s in resume_set]
    missing = [s for s in jd_extracted.skills if s not in resume_set]
    additional = [s for s in resume_extracted.skills if s not in jd_set]

    warnings: list[str] = []
    if jd_extracted.skills:
        skill_match_pct = round((len(matched) / len(jd_extracted.skills)) * 100.0, 2)
    else:
        skill_match_pct = 0.0
        warnings.append(
            "No known taxonomy skills were detected in the job description; skill match defaulted to 0%."
        )

    return SkillComparisonResult(
        resume_skills=resume_extracted.skills,
        jd_skills=jd_extracted.skills,
        matched_skills=matched,
        missing_skills=missing,
        additional_skills=additional,
        matched_by_category=_group_skills_by_category(matched),
        missing_by_category=_group_skills_by_category(missing),
        skill_match_percentage=skill_match_pct,
        warnings=warnings,
    )
