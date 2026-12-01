"""Generative AI resume analysis service powered by Google Gemini."""

from __future__ import annotations

from collections.abc import Sequence
import time
from typing import Any, Protocol

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.schemas.ai_schema import AIAnalysisResult, CategoryEvaluation
from app.schemas.nlp_schema import SkillComparisonResult
from app.schemas.resume_schema import ResumeSections
from app.services.nlp_processor import compare_resume_and_jd
from app.utils.prompt_templates import SYSTEM_INSTRUCTION, build_resume_analysis_prompt

_TRANSIENT_HTTP_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


class AIAnalyzerError(Exception):
    """Base exception for Generative AI analysis errors."""


class AIConfigurationError(AIAnalyzerError):
    """Raised when required AI provider configuration (such as API key) is missing."""


class AIProviderUnavailableError(AIAnalyzerError):
    """Raised when Gemini is temporarily unavailable or rate-limited (503 / 429)."""


class AIProviderError(AIAnalyzerError):
    """Raised when the upstream AI provider fails or rejects the request."""


class AIResponseParseError(AIAnalyzerError):
    """Raised when the AI response is empty or fails structured schema validation."""


class AIAnalyzer(Protocol):
    """Interface for AI resume analysis providers."""

    def analyze(
        self,
        resume_text: str,
        job_description: str,
        *,
        nlp_comparison: SkillComparisonResult | None = None,
        resume_sections: ResumeSections | None = None,
    ) -> AIAnalysisResult:
        """Analyze resume text against a job description and return structured results."""
        ...


def _is_transient_api_error(exc: genai_errors.APIError) -> bool:
    """Return True if the Gemini API error is a temporary capacity or rate-limit failure."""
    code = getattr(exc, "code", None)
    if code in _TRANSIENT_HTTP_CODES:
        return True
    message = str(exc).upper()
    return "UNAVAILABLE" in message or "RESOURCE_EXHAUSTED" in message or "503" in message or "429" in message


class GeminiAIAnalyzer:
    """Google Gemini implementation with retries, fallback models, and Structured Outputs."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        *,
        fallback_models: Sequence[str] = ("gemini-2.5-flash-lite",),
        max_retries: int = 2,
        retry_base_delay: float = 1.5,
        client: Any = None,
        temperature: float = 0.2,
    ) -> None:
        if client is None and (not api_key or not api_key.strip()):
            raise AIConfigurationError(
                "GEMINI_API_KEY is missing. Add your Google Gemini API key to `.env`."
            )
        self.model = model
        self.fallback_models = tuple(m for m in fallback_models if m and m != model)
        self.max_retries = max(0, max_retries)
        self.retry_base_delay = max(0.0, retry_base_delay)
        self.temperature = temperature
        self._client = client if client is not None else genai.Client(api_key=api_key.strip())

    def _call_model_with_retries(
        self,
        model_name: str,
        prompt: str,
        config: types.GenerateContentConfig,
    ) -> Any:
        """Call a single Gemini model with exponential backoff on transient 503/429 errors."""
        for attempt in range(self.max_retries + 1):
            try:
                return self._client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
            except genai_errors.APIError as exc:
                if not _is_transient_api_error(exc):
                    raise
                if attempt < self.max_retries:
                    delay = self.retry_base_delay * (2**attempt)
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise

    def analyze(
        self,
        resume_text: str,
        job_description: str,
        *,
        nlp_comparison: SkillComparisonResult | None = None,
        resume_sections: ResumeSections | None = None,
    ) -> AIAnalysisResult:
        """Send resume, JD, and optional NLP baseline to Gemini and validate JSON output."""
        if not resume_text or not resume_text.strip():
            raise ValueError("Resume text cannot be empty.")
        if not job_description or not job_description.strip():
            raise ValueError("Job description cannot be empty.")

        prompt = build_resume_analysis_prompt(
            resume_text=resume_text,
            job_description=job_description,
            nlp_comparison=nlp_comparison,
        )

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=AIAnalysisResult,
            temperature=self.temperature,
        )

        candidate_models = (self.model, *self.fallback_models)
        last_transient_error: genai_errors.APIError | None = None

        for idx, model_name in enumerate(candidate_models):
            try:
                response = self._call_model_with_retries(model_name, prompt, config)
                return self._parse_response(response)
            except genai_errors.APIError as exc:
                if _is_transient_api_error(exc):
                    last_transient_error = exc
                    continue
                # If a fallback model ID is unavailable/404 and we already saw a 503, try next fallback.
                if idx > 0 and getattr(exc, "code", None) == 404 and last_transient_error is not None:
                    continue
                raise AIProviderError(f"Gemini API error: {exc}") from exc
            except AIResponseParseError:
                raise
            except Exception as exc:
                raise AIProviderError(f"Unexpected error calling Gemini API: {exc}") from exc

        raise AIProviderUnavailableError(
            f"Gemini is temporarily unavailable due to high demand after retrying "
            f"{', '.join(candidate_models)}. Please try again in a few moments or set "
            f"use_mock_ai=true for offline testing. Upstream error: {last_transient_error}"
        ) from last_transient_error

    @staticmethod
    def _parse_response(response: Any) -> AIAnalysisResult:
        """Extract and validate `AIAnalysisResult` from a Gemini SDK response."""
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, AIAnalysisResult):
            return parsed
        if isinstance(parsed, dict):
            try:
                return AIAnalysisResult.model_validate(parsed)
            except ValidationError as exc:
                raise AIResponseParseError(f"Gemini returned invalid structured payload: {exc}") from exc

        raw_text = getattr(response, "text", None)
        if not raw_text or not str(raw_text).strip():
            raise AIResponseParseError("Gemini returned an empty response.")

        try:
            return AIAnalysisResult.model_validate_json(str(raw_text))
        except ValidationError as exc:
            raise AIResponseParseError(f"Gemini response failed schema validation: {exc}") from exc


class MockAIAnalyzer:
    """Deterministic offline analyzer for local testing without a Gemini API key."""

    def analyze(
        self,
        resume_text: str,
        job_description: str,
        *,
        nlp_comparison: SkillComparisonResult | None = None,
        resume_sections: ResumeSections | None = None,
    ) -> AIAnalysisResult:
        """Build a valid `AIAnalysisResult` deterministically from NLP and section signals."""
        if not resume_text or not resume_text.strip():
            raise ValueError("Resume text cannot be empty.")
        if not job_description or not job_description.strip():
            raise ValueError("Job description cannot be empty.")

        nlp = nlp_comparison or compare_resume_and_jd(resume_text, job_description)
        skill_score = round(nlp.skill_match_percentage)

        has_experience = bool(resume_sections and resume_sections.experience.strip())
        has_education = bool(resume_sections and resume_sections.education.strip())
        has_projects = bool(resume_sections and resume_sections.projects.strip())

        exp_score = 70 if has_experience else 35
        edu_score = 75 if has_education else 40
        proj_score = 75 if has_projects else 40

        strengths = (
            [f"Demonstrated skills in: {', '.join(nlp.matched_skills[:5])}"]
            if nlp.matched_skills
            else ["Resume provides foundational background for review."]
        )

        return AIAnalysisResult(
            matched_skills=nlp.matched_skills,
            missing_skills=nlp.missing_skills,
            equivalent_skills=[],
            unverified_requirements=nlp.missing_skills,
            strengths=strengths,
            experience_analysis=(
                "Experience section detected; manual or live Gemini review recommended for depth."
                if has_experience
                else "No explicit experience section detected in parsed text."
            ),
            education_analysis=(
                "Education section detected in resume."
                if has_education
                else "Education details not clearly separated in a dedicated section."
            ),
            project_analysis=(
                "Projects section detected in resume."
                if has_projects
                else "No dedicated projects section detected."
            ),
            ats_suggestions=[
                "Ensure exact required keywords from the job description appear in context where accurate.",
                "Use standard section headings (Summary, Skills, Experience, Projects, Education).",
            ],
            recommendations=[
                "Add measurable outcomes (metrics, latency, scale) to project and experience bullets.",
                "Running in offline mock AI mode; set GEMINI_API_KEY in .env for live Gemini analysis.",
            ],
            technical_skills_eval=CategoryEvaluation(
                score=skill_score,
                fit_level="strong" if skill_score >= 80 else "moderate" if skill_score >= 55 else "partial",
                evidence=nlp.matched_skills[:5],
                rationale=f"Deterministic NLP matched {len(nlp.matched_skills)} of {len(nlp.jd_skills)} JD skills.",
            ),
            experience_eval=CategoryEvaluation(
                score=exp_score,
                fit_level="moderate" if has_experience else "weak",
                evidence=["Experience section present"] if has_experience else [],
                rationale="Evaluated from parsed resume sections (mock mode).",
            ),
            education_eval=CategoryEvaluation(
                score=edu_score,
                fit_level="moderate" if has_education else "not_mentioned",
                evidence=["Education section present"] if has_education else [],
                rationale="Evaluated from parsed resume sections (mock mode).",
            ),
            project_eval=CategoryEvaluation(
                score=proj_score,
                fit_level="moderate" if has_projects else "not_mentioned",
                evidence=["Projects section present"] if has_projects else [],
                rationale="Evaluated from parsed resume sections (mock mode).",
            ),
        )


def get_ai_analyzer(
    settings: Settings | None = None,
    *,
    allow_mock: bool = False,
    force_mock: bool = False,
) -> AIAnalyzer:
    """Return configured Gemini analyzer, or `MockAIAnalyzer` when forced or allowed without a key."""
    if force_mock:
        return MockAIAnalyzer()
    app_settings = settings or get_settings()
    if app_settings.gemini_api_key and app_settings.gemini_api_key.strip():
        return GeminiAIAnalyzer(
            api_key=app_settings.gemini_api_key,
            model=app_settings.gemini_model,
            fallback_models=app_settings.gemini_fallback_model_list,
            max_retries=app_settings.gemini_max_retries,
        )
    if allow_mock:
        return MockAIAnalyzer()
    raise AIConfigurationError(
        "GEMINI_API_KEY is not configured. Set it in `.env` or enable mock mode."
    )
