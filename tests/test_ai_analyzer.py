"""Unit tests for Phase 4 Gemini AI analyzer, prompts, and error handling."""

from types import SimpleNamespace

from google.genai import errors as genai_errors
import pytest

from app.config import Settings
from app.schemas.ai_schema import AIAnalysisResult, CategoryEvaluation, EquivalentSkillMatch
from app.schemas.resume_schema import ResumeSections
from app.services.ai_analyzer import (
    AIConfigurationError,
    AIProviderError,
    AIResponseParseError,
    GeminiAIAnalyzer,
    MockAIAnalyzer,
    get_ai_analyzer,
)
from app.services.nlp_processor import compare_resume_and_jd
from app.utils.prompt_templates import build_resume_analysis_prompt


def _sample_ai_result() -> AIAnalysisResult:
    return AIAnalysisResult(
        matched_skills=["Python", "SQL"],
        missing_skills=["Docker"],
        equivalent_skills=[
            EquivalentSkillMatch(
                jd_skill="FastAPI",
                candidate_skill="Flask",
                explanation="Candidate built REST APIs with Flask, transferable to FastAPI.",
            )
        ],
        unverified_requirements=["AWS"],
        strengths=["Built backend REST APIs in Python and SQL."],
        experience_analysis="1 year of Python backend internship experience.",
        education_analysis="B.Tech in Computer Science matches degree requirement.",
        project_analysis="Built a task tracker API with SQLite.",
        ats_suggestions=["Add a dedicated Skills heading with exact keywords."],
        recommendations=["Include measurable latency or throughput results in project bullets."],
        technical_skills_eval=CategoryEvaluation(
            score=78,
            fit_level="moderate",
            evidence=["Python", "SQL", "Flask REST APIs"],
            rationale="Core Python and SQL match; Flask transfers well to FastAPI.",
        ),
        experience_eval=CategoryEvaluation(
            score=70,
            fit_level="moderate",
            evidence=["Python backend internship"],
            rationale="Relevant internship experience.",
        ),
        education_eval=CategoryEvaluation(
            score=90,
            fit_level="strong",
            evidence=["B.Tech in Computer Science"],
            rationale="Directly meets Computer Science degree requirement.",
        ),
        project_eval=CategoryEvaluation(
            score=82,
            fit_level="moderate",
            evidence=["Task tracker REST API"],
            rationale="Relevant backend API project.",
        ),
    )


class _FakeModels:
    def __init__(self, response: object = None, exc: Exception | None = None) -> None:
        self._response = response
        self._exc = exc
        self.last_call: dict | None = None

    def generate_content(self, *, model: str, contents: str, config: object) -> object:
        self.last_call = {"model": model, "contents": contents, "config": config}
        if self._exc is not None:
            raise self._exc
        return self._response


class _FakeClient:
    def __init__(self, models: _FakeModels) -> None:
        self.models = models


def test_gemini_analyzer_requires_api_key_when_no_client_given() -> None:
    with pytest.raises(AIConfigurationError):
        GeminiAIAnalyzer(api_key="")


def test_gemini_analyzer_parses_json_text_and_passes_prompt_context() -> None:
    expected = _sample_ai_result()
    fake_models = _FakeModels(response=SimpleNamespace(parsed=None, text=expected.model_dump_json()))
    analyzer = GeminiAIAnalyzer(api_key="test-key", model="gemini-2.5-flash", client=_FakeClient(fake_models))

    resume_text = "Rahul Sharma\nSkills: Python, SQL, Flask\nEducation: B.Tech CS"
    jd = "Looking for Python, FastAPI, SQL, Docker, AWS developer."
    nlp = compare_resume_and_jd(resume_text, jd)
    sections = ResumeSections(skills="Python, SQL, Flask", education="B.Tech CS")

    result = analyzer.analyze(resume_text, jd, nlp_comparison=nlp, resume_sections=sections)

    assert result == expected
    assert fake_models.last_call is not None
    assert fake_models.last_call["model"] == "gemini-2.5-flash"
    prompt_sent = fake_models.last_call["contents"]
    assert "<RESUME_TEXT>" in prompt_sent
    assert "<JOB_DESCRIPTION>" in prompt_sent
    assert "<NLP_SKILL_BASELINE>" in prompt_sent
    assert "<DETECTED_RESUME_SECTIONS>" in prompt_sent
    config_sent = fake_models.last_call["config"]
    assert config_sent.response_mime_type == "application/json"
    assert config_sent.response_schema is AIAnalysisResult


def test_gemini_analyzer_accepts_pre_parsed_model_response() -> None:
    expected = _sample_ai_result()
    fake_models = _FakeModels(response=SimpleNamespace(parsed=expected, text=None))
    analyzer = GeminiAIAnalyzer(api_key="test-key", client=_FakeClient(fake_models))

    result = analyzer.analyze("Python developer", "Need Python developer")
    assert result.education_eval.score == 90


def test_gemini_analyzer_raises_parse_error_on_empty_or_invalid_json() -> None:
    empty_models = _FakeModels(response=SimpleNamespace(parsed=None, text="   "))
    analyzer_empty = GeminiAIAnalyzer(api_key="test-key", client=_FakeClient(empty_models))
    with pytest.raises(AIResponseParseError, match="empty response"):
        analyzer_empty.analyze("Python dev", "Need Python")

    bad_json_models = _FakeModels(response=SimpleNamespace(parsed=None, text='{"matched_skills": ["Python"]}'))
    analyzer_bad = GeminiAIAnalyzer(api_key="test-key", client=_FakeClient(bad_json_models))
    with pytest.raises(AIResponseParseError, match="schema validation"):
        analyzer_bad.analyze("Python dev", "Need Python")


def test_gemini_analyzer_wraps_api_errors_as_provider_error() -> None:
    api_err = genai_errors.APIError(429, {"error": {"message": "Rate limit exceeded"}}, None)
    fake_models = _FakeModels(exc=api_err)
    analyzer = GeminiAIAnalyzer(api_key="test-key", client=_FakeClient(fake_models))

    with pytest.raises(AIProviderError, match="Gemini API error"):
        analyzer.analyze("Python dev", "Need Python")


def test_mock_ai_analyzer_produces_valid_result_offline() -> None:
    analyzer = MockAIAnalyzer()
    sections = ResumeSections(
        skills="Python, SQL, FastAPI",
        experience="Backend Intern at Acme",
        projects="Resume Analyzer",
        education="B.Tech CS",
    )
    result = analyzer.analyze(
        "Skills: Python, SQL, FastAPI\nExperience: Backend Intern",
        "Required: Python, SQL, FastAPI, Docker",
        resume_sections=sections,
    )

    assert "Python" in result.matched_skills
    assert "Docker" in result.missing_skills
    assert result.technical_skills_eval.score == 75
    assert result.experience_eval.score == 70


def test_get_ai_analyzer_factory_modes() -> None:
    empty_settings = Settings(gemini_api_key="")
    with pytest.raises(AIConfigurationError):
        get_ai_analyzer(empty_settings, allow_mock=False)

    mock_analyzer = get_ai_analyzer(empty_settings, allow_mock=True)
    assert isinstance(mock_analyzer, MockAIAnalyzer)

    configured_settings = Settings(gemini_api_key="fake-demo-key", gemini_model="gemini-2.5-flash")
    gemini_analyzer = get_ai_analyzer(configured_settings)
    assert isinstance(gemini_analyzer, GeminiAIAnalyzer)
    assert gemini_analyzer.model == "gemini-2.5-flash"


def test_prompt_template_excludes_personal_details_section() -> None:
    sections = ResumeSections(
        personal_details="Rahul Sharma | rahul@example.com | +91-9999999999",
        skills="Python, FastAPI",
    )
    prompt = build_resume_analysis_prompt(
        "Rahul Sharma\nSkills: Python, FastAPI",
        "Python developer",
        resume_sections=sections,
    )
    assert "[SKILLS]" in prompt
    assert "[PERSONAL_DETAILS]" not in prompt
