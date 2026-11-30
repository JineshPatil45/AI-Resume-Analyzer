"""Deterministic NLP service for preprocessing, skill extraction, and JD matching."""

from __future__ import annotations

import math
import re
from collections import Counter

from app.schemas.nlp_schema import ExtractedSkills, SkillComparisonResult
from app.utils.skills_taxonomy import SKILL_CATEGORY_MAP, SKILLS_TAXONOMY, SkillDefinition

STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
        "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
        "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
        "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
        "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
        "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
        "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
        "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
        "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
        "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
        "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
        "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
        "your", "yours", "yourself", "yourselves",
        # Common resume/JD filler words
        "experience", "years", "year", "work", "working", "team", "role", "candidate",
        "responsibilities", "requirements", "required", "preferred", "strong", "good",
        "knowledge", "skills", "skill", "using", "used", "build", "building", "develop",
        "developed", "development", "including", "ability", "etc",
    }
)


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


def preprocess_text(text: str) -> str:
    """Normalize text for general keyword/similarity analysis while preserving tech tokens."""
    normalized = text.lower()
    normalized = re.sub(r"[^a-z0-9+#./\-\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def tokenize(text: str, *, remove_stop_words: bool = True) -> list[str]:
    """Split text into cleaned tokens, optionally removing stop words."""
    cleaned = preprocess_text(text)
    tokens: list[str] = []
    for raw_token in cleaned.split():
        token = raw_token.strip(".-/")
        if not token:
            continue
        if len(token) == 1 and token not in {"c", "r"}:
            continue
        if remove_stop_words and token in STOP_WORDS:
            continue
        tokens.append(token)
    return tokens


def extract_keywords(text: str, top_n: int = 15) -> list[str]:
    """Return the most frequent meaningful tokens from a document."""
    tokens = tokenize(text, remove_stop_words=True)
    if not tokens:
        return []
    counts = Counter(tokens)
    return [word for word, _ in counts.most_common(top_n)]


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


def _build_ngrams(tokens: list[str]) -> list[str]:
    """Build unigrams and bigrams so multi-word phrases contribute to similarity."""
    bigrams = [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


def compute_tfidf_similarity(text_a: str, text_b: str) -> float:
    """Compute TF-IDF cosine similarity (0-100) between two texts using unigrams + bigrams."""
    tokens_a = _build_ngrams(tokenize(text_a, remove_stop_words=True))
    tokens_b = _build_ngrams(tokenize(text_b, remove_stop_words=True))

    if not tokens_a or not tokens_b:
        return 0.0

    tf_a = Counter(tokens_a)
    tf_b = Counter(tokens_b)
    vocab = set(tf_a.keys()) | set(tf_b.keys())

    # Smoothed IDF across the 2-document pair (resume, job description).
    vec_a: dict[str, float] = {}
    vec_b: dict[str, float] = {}
    for term in vocab:
        df = (1 if term in tf_a else 0) + (1 if term in tf_b else 0)
        idf = math.log((1 + 2) / (1 + df)) + 1.0
        vec_a[term] = (tf_a[term] / len(tokens_a)) * idf
        vec_b[term] = (tf_b[term] / len(tokens_b)) * idf

    dot = sum(vec_a[t] * vec_b[t] for t in vocab)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    similarity = (dot / (norm_a * norm_b)) * 100.0
    return round(min(max(similarity, 0.0), 100.0), 2)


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

    keyword_sim_pct = compute_tfidf_similarity(resume_text, job_description)

    return SkillComparisonResult(
        resume_skills=resume_extracted.skills,
        jd_skills=jd_extracted.skills,
        matched_skills=matched,
        missing_skills=missing,
        additional_skills=additional,
        matched_by_category=_group_skills_by_category(matched),
        missing_by_category=_group_skills_by_category(missing),
        skill_match_percentage=skill_match_pct,
        keyword_similarity_percentage=keyword_sim_pct,
        resume_top_keywords=extract_keywords(resume_text, top_n=12),
        jd_top_keywords=extract_keywords(job_description, top_n=12),
        warnings=warnings,
    )
