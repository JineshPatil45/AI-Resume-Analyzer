"""API integration tests for Phase 6 FastAPI endpoints and HTTP error mapping."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import create_app
from app.routes.analysis_routes import get_ai_analyzer_override
from app.schemas.ai_schema import AIAnalysisResult, CategoryEvaluation
from app.services.ai_analyzer import AIProviderError, AIResponseParseError
from app.utils.file_validator import MAX_FILE_SIZE_BYTES
from tests.test_parser import _build_docx_bytes, _build_pdf_bytes


def _sample_ai_result() -> AIAnalysisResult:
    return AIAnalysisResult(
        matched_skills=["Python", "FastAPI", "PostgreSQL"],
        missing_skills=["Docker"],
        equivalent_skills=[],
        unverified_requirements=["AWS"],
        strengths=["Solid FastAPI and PostgreSQL experience."],
        experience_analysis="1 year backend internship.",
        education_analysis="B.Tech Computer Science.",
        project_analysis="Built REST APIs.",
        ats_suggestions=["Keep standard headings."],
        recommendations=["Add measurable metrics."],
        technical_skills_eval=CategoryEvaluation(
            score=85, fit_level="strong", evidence=["Python", "FastAPI"], rationale="Strong fit."
        ),
        experience_eval=CategoryEvaluation(
            score=70, fit_level="moderate", evidence=["Backend Intern"], rationale="Relevant intern work."
        ),
        education_eval=CategoryEvaluation(
            score=80, fit_level="strong", evidence=["B.Tech CS"], rationale="Degree matches."
        ),
        project_eval=CategoryEvaluation(
            score=90, fit_level="strong", evidence=["REST API project"], rationale="Great project."
        ),
    )


class _StubGeminiAnalyzer:
    def analyze(self, resume_text: str, job_description: str, **kwargs: object) -> AIAnalysisResult:
        return _sample_ai_result()


class _FailingProviderAnalyzer:
    def analyze(self, resume_text: str, job_description: str, **kwargs: object) -> AIAnalysisResult:
        raise AIProviderError("Upstream Gemini timeout")


class _BadParseAnalyzer:
    def analyze(self, resume_text: str, job_description: str, **kwargs: object) -> AIAnalysisResult:
        raise AIResponseParseError("Malformed JSON from Gemini")


def _make_client(
    tmp_path: Path,
    *,
    gemini_api_key: str = "",
    analyzer_override: object | None = None,
) -> TestClient:
    db_url = f"sqlite:///{(tmp_path / 'test_api.db').as_posix()}"
    settings = Settings(gemini_api_key=gemini_api_key, database_url=db_url)
    app = create_app(settings)
    app.dependency_overrides[get_settings] = lambda: settings
    if analyzer_override is not None:
        app.dependency_overrides[get_ai_analyzer_override] = lambda: analyzer_override
    return TestClient(app)


def test_extract_resume_pdf_and_docx_endpoints(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    pdf_bytes = _build_pdf_bytes(
        ["Rahul Sharma\nrahul@example.com\n\nSkills\nPython, FastAPI, SQL"]
    )
    pdf_resp = client.post(
        "/api/resume/extract",
        files={"file": ("rahul.pdf", pdf_bytes, "application/pdf")},
    )
    assert pdf_resp.status_code == 200
    pdf_data = pdf_resp.json()
    assert pdf_data["file_type"] == "pdf"
    assert "FastAPI" in pdf_data["sections"]["skills"]

    docx_bytes = _build_docx_bytes(paragraphs=["Skills", "Python, Docker"])
    docx_resp = client.post(
        "/api/resume/extract",
        files={
            "file": (
                "rahul.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert docx_resp.status_code == 200
    assert docx_resp.json()["file_type"] == "docx"


def test_extract_resume_error_status_codes(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    bad_ext = client.post(
        "/api/resume/extract",
        files={"file": ("resume.txt", b"hello", "text/plain")},
    )
    assert bad_ext.status_code == 400

    corrupted = client.post(
        "/api/resume/extract",
        files={"file": ("broken.pdf", b"%PDF-1.4\nbroken", "application/pdf")},
    )
    assert corrupted.status_code == 400

    too_big = client.post(
        "/api/resume/extract",
        files={"file": ("huge.pdf", b"%PDF-" + b"x" * MAX_FILE_SIZE_BYTES, "application/pdf")},
    )
    assert too_big.status_code == 413

    empty = client.post(
        "/api/resume/extract",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert empty.status_code == 422

    blank_pdf = _build_pdf_bytes([""])
    scanned = client.post(
        "/api/resume/extract",
        files={"file": ("scanned.pdf", blank_pdf, "application/pdf")},
    )
    assert scanned.status_code == 422


def test_analyze_file_endpoint_with_mock_ai_and_custom_weights(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    pdf_bytes = _build_pdf_bytes(
        [
            "Rahul Sharma\n\nSkills\nPython, FastAPI, PostgreSQL\n\n"
            "Experience\nBackend Developer Intern\n\nEducation\nB.Tech CS"
        ]
    )

    resp = client.post(
        "/api/analyze",
        files={"file": ("rahul.pdf", pdf_bytes, "application/pdf")},
        data={
            "job_description": "Hiring Python developer with FastAPI, PostgreSQL, Docker.",
            "use_mock_ai": "true",
            "technical_weight": "0.5",
            "experience_weight": "0.2",
            "education_weight": "0.1",
            "projects_weight": "0.2",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ai_mode"] == "mock"
    assert body["filename"] == "rahul.pdf"
    assert body["analysis_id"] is not None
    assert body["resume_id"] is not None
    assert "FastAPI" in body["nlp_comparison"]["matched_skills"]
    assert "Docker" in body["nlp_comparison"]["missing_skills"]
    assert body["scoring"]["weights"]["technical_skills"] == 0.5
    assert 0.0 <= body["scoring"]["overall_score"] <= 100.0


def test_analyze_file_endpoint_with_injected_gemini_analyzer(tmp_path: Path) -> None:
    client = _make_client(tmp_path, analyzer_override=_StubGeminiAnalyzer())
    pdf_bytes = _build_pdf_bytes(["Skills\nPython, FastAPI, PostgreSQL"])

    resp = client.post(
        "/api/analyze",
        files={"file": ("candidate.pdf", pdf_bytes, "application/pdf")},
        data={"job_description": "Need Python, FastAPI, PostgreSQL, Docker."},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ai_mode"] == "gemini"
    assert body["ai_analysis"]["strengths"] == ["Solid FastAPI and PostgreSQL experience."]


def test_analyze_endpoint_validation_and_upstream_error_codes(tmp_path: Path) -> None:
    no_key_client = _make_client(tmp_path, gemini_api_key="")
    pdf_bytes = _build_pdf_bytes(["Skills\nPython"])

    missing_key = no_key_client.post(
        "/api/analyze",
        files={"file": ("a.pdf", pdf_bytes, "application/pdf")},
        data={"job_description": "Need Python"},
    )
    assert missing_key.status_code == 503

    empty_jd = no_key_client.post(
        "/api/analyze",
        files={"file": ("a.pdf", pdf_bytes, "application/pdf")},
        data={"job_description": "   ", "use_mock_ai": "true"},
    )
    assert empty_jd.status_code == 422

    bad_weights = no_key_client.post(
        "/api/analyze",
        files={"file": ("a.pdf", pdf_bytes, "application/pdf")},
        data={
            "job_description": "Need Python",
            "use_mock_ai": "true",
            "technical_weight": "0.9",
        },
    )
    assert bad_weights.status_code == 422

    provider_err_client = _make_client(tmp_path, analyzer_override=_FailingProviderAnalyzer())
    upstream_fail = provider_err_client.post(
        "/api/analyze",
        files={"file": ("a.pdf", pdf_bytes, "application/pdf")},
        data={"job_description": "Need Python"},
    )
    assert upstream_fail.status_code == 502

    parse_err_client = _make_client(tmp_path, analyzer_override=_BadParseAnalyzer())
    parse_fail = parse_err_client.post(
        "/api/analyze",
        files={"file": ("a.pdf", pdf_bytes, "application/pdf")},
        data={"job_description": "Need Python"},
    )
    assert parse_fail.status_code == 502


def test_analyze_text_endpoint(tmp_path: Path) -> None:
    client = _make_client(tmp_path, analyzer_override=_StubGeminiAnalyzer())
    resp = client.post(
        "/api/analyze/text",
        json={
            "resume_text": "Python FastAPI PostgreSQL developer",
            "job_description": "Seeking Python, FastAPI, PostgreSQL, Docker developer",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["filename"] is None
    assert body["parsed_resume"] is None
    assert body["ai_mode"] == "gemini"
    assert body["analysis_id"] is not None
    assert body["scoring"]["overall_score"] > 0
