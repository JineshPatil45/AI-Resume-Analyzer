"""Edge-case, resilience, and sample-resume verification tests for Phase 8."""

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app.config import Settings, get_settings
from app.database.connection import get_db
from app.main import create_app
from app.services.ai_analyzer import MockAIAnalyzer
from app.services.nlp_processor import compare_resume_and_jd
from app.services.resume_parser import parse_resume
from app.services.scoring_engine import calculate_candidate_score
from app.utils.prompt_templates import build_resume_analysis_prompt
from tests.test_parser import _build_pdf_bytes


def _make_isolated_client(tmp_path: Path) -> TestClient:
    db_url = f"sqlite:///{(tmp_path / 'edge.db').as_posix()}"
    settings = Settings(gemini_api_key="", database_url=db_url)
    app = create_app(settings)
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app)


def test_very_long_multipage_resume_and_prompt_truncation(tmp_path: Path) -> None:
    # 10-page PDF (~40,000+ chars)
    repeated_block = (
        "Experience\nBuilt Python FastAPI microservices and PostgreSQL pipelines. " * 40
    )
    pages = ["Rahul Sharma\nSkills\nPython, FastAPI, PostgreSQL, Docker\n" + repeated_block]
    pages.extend([repeated_block for _ in range(9)])
    long_pdf = _build_pdf_bytes(pages)

    client = _make_isolated_client(tmp_path)
    resp = client.post(
        "/api/analyze",
        files={"file": ("long_resume.pdf", long_pdf, "application/pdf")},
        data={
            "job_description": "Seeking Python, FastAPI, PostgreSQL, Docker developer.",
            "use_mock_ai": "true",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["parsed_resume"]["page_count"] == 10
    assert "FastAPI" in body["nlp_comparison"]["matched_skills"]

    prompt = build_resume_analysis_prompt(
        body["parsed_resume"]["raw_text"],
        "Python developer",
        max_resume_chars=1000,
    )
    assert "resume truncated at 1000 characters" in prompt


def test_duplicate_submissions_create_independent_records(tmp_path: Path) -> None:
    client = _make_isolated_client(tmp_path)
    pdf_bytes = _build_pdf_bytes(["Skills\nPython, FastAPI, SQL\nEducation\nB.Tech CS"])

    first = client.post(
        "/api/analyze",
        files={"file": ("dup.pdf", pdf_bytes, "application/pdf")},
        data={"job_description": "Need Python, FastAPI, SQL", "use_mock_ai": "true"},
    )
    second = client.post(
        "/api/analyze",
        files={"file": ("dup.pdf", pdf_bytes, "application/pdf")},
        data={"job_description": "Need Python, FastAPI, SQL", "use_mock_ai": "true"},
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["analysis_id"] != second.json()["analysis_id"]
    assert client.get("/api/history").json()["total"] == 2


def test_database_failure_returns_500_without_leaking_sql(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'broken.db').as_posix()}"
    settings = Settings(gemini_api_key="", database_url=db_url)
    app = create_app(settings)

    class _BrokenSession:
        def scalar(self, *args: object, **kwargs: object) -> object:
            raise OperationalError("SELECT 1", {}, Exception("disk I/O error"))

        def close(self) -> None:
            pass

    def _broken_db() -> object:
        yield _BrokenSession()

    app.dependency_overrides[get_db] = _broken_db
    client = TestClient(app)

    resp = client.get("/api/history")
    assert resp.status_code == 500
    detail = resp.json()["detail"]
    assert "Database operation failed" in detail
    assert "disk I/O error" not in detail


def test_sample_resumes_parse_and_score_in_expected_order() -> None:
    samples_dir = Path(__file__).resolve().parent.parent / "sample_resumes"
    jd_path = samples_dir / "sample_job_description.txt"
    jd = jd_path.read_text(encoding="utf-8")

    scores: dict[str, float] = {}
    for name in (
        "rahul_sharma_backend.pdf",
        "asha_patel_fullstack.docx",
        "vikram_joshi_junior.pdf",
    ):
        parsed = parse_resume(samples_dir / name)
        nlp = compare_resume_and_jd(parsed.raw_text, jd)
        ai_res = MockAIAnalyzer().analyze(
            parsed.raw_text, jd, nlp_comparison=nlp, resume_sections=parsed.sections
        )
        scoring = calculate_candidate_score(ai_res, nlp_comparison=nlp)
        scores[name] = scoring.overall_score

    assert scores["rahul_sharma_backend.pdf"] > scores["asha_patel_fullstack.docx"]
    assert scores["asha_patel_fullstack.docx"] > scores["vikram_joshi_junior.pdf"]
