"""Shared orchestration pipeline connecting parsing, NLP, Gemini AI, and scoring."""

from __future__ import annotations

from app.schemas.analysis_schema import AnalysisResponse
from app.services.ai_analyzer import AIAnalyzer, MockAIAnalyzer
from app.services.nlp_processor import compare_resume_and_jd
from app.services.resume_parser import parse_resume_bytes
from app.services.scoring_engine import calculate_candidate_score


def run_file_analysis_pipeline(
    filename: str,
    file_bytes: bytes,
    job_description: str,
    *,
    ai_analyzer: AIAnalyzer,
) -> AnalysisResponse:
    """Parse an uploaded PDF/DOCX resume and run the complete analysis pipeline."""
    parsed_resume = parse_resume_bytes(filename=filename, content=file_bytes)
    nlp_comparison = compare_resume_and_jd(parsed_resume.raw_text, job_description)
    ai_analysis = ai_analyzer.analyze(
        parsed_resume.raw_text,
        job_description,
        nlp_comparison=nlp_comparison,
        resume_sections=parsed_resume.sections,
    )
    scoring = calculate_candidate_score(ai_analysis, nlp_comparison=nlp_comparison)
    ai_mode = "mock" if isinstance(ai_analyzer, MockAIAnalyzer) else "gemini"

    return AnalysisResponse(
        filename=parsed_resume.filename,
        file_type=parsed_resume.file_type,
        ai_mode=ai_mode,
        parsed_resume=parsed_resume,
        nlp_comparison=nlp_comparison,
        ai_analysis=ai_analysis,
        scoring=scoring,
    )
