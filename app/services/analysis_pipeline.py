"""Shared orchestration pipeline connecting parsing, NLP, Gemini AI, and scoring."""

from __future__ import annotations

from app.schemas.analysis_schema import AnalysisResponse
from app.schemas.resume_schema import ParsedResume
from app.schemas.scoring_schema import ScoringWeights
from app.services.ai_analyzer import AIAnalyzer, MockAIAnalyzer
from app.services.nlp_processor import compare_resume_and_jd
from app.services.resume_parser import parse_resume_bytes
from app.services.scoring_engine import calculate_candidate_score


def run_text_analysis_pipeline(
    resume_text: str,
    job_description: str,
    *,
    ai_analyzer: AIAnalyzer,
    weights: ScoringWeights | None = None,
    parsed_resume: ParsedResume | None = None,
) -> AnalysisResponse:
    """Execute NLP matching, AI analysis, and weighted scoring for extracted resume text."""
    nlp_comparison = compare_resume_and_jd(resume_text, job_description)
    ai_analysis = ai_analyzer.analyze(
        resume_text,
        job_description,
        nlp_comparison=nlp_comparison,
        resume_sections=parsed_resume.sections if parsed_resume else None,
    )
    scoring = calculate_candidate_score(
        ai_analysis,
        nlp_comparison=nlp_comparison,
        weights=weights,
    )
    ai_mode = "mock" if isinstance(ai_analyzer, MockAIAnalyzer) else "gemini"

    return AnalysisResponse(
        filename=parsed_resume.filename if parsed_resume else None,
        file_type=parsed_resume.file_type if parsed_resume else None,
        ai_mode=ai_mode,
        parsed_resume=parsed_resume,
        nlp_comparison=nlp_comparison,
        ai_analysis=ai_analysis,
        scoring=scoring,
    )


def run_file_analysis_pipeline(
    filename: str,
    file_bytes: bytes,
    job_description: str,
    *,
    ai_analyzer: AIAnalyzer,
    weights: ScoringWeights | None = None,
) -> AnalysisResponse:
    """Parse an uploaded PDF/DOCX resume and run the complete analysis pipeline."""
    parsed_resume = parse_resume_bytes(filename=filename, content=file_bytes)
    return run_text_analysis_pipeline(
        parsed_resume.raw_text,
        job_description,
        ai_analyzer=ai_analyzer,
        weights=weights,
        parsed_resume=parsed_resume,
    )
