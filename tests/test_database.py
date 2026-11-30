"""Database persistence, CRUD, and history endpoint tests for Phase 7."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import create_app
from app.services.history_service import get_resume_record
from tests.test_parser import _build_docx_bytes, _build_pdf_bytes


def _make_db_client(tmp_path: Path, *, store_extracted_text: bool = True) -> tuple[TestClient, object]:
    db_url = f"sqlite:///{(tmp_path / 'phase7.db').as_posix()}"
    settings = Settings(
        gemini_api_key="",
        database_url=db_url,
        store_extracted_text=store_extracted_text,
    )
    app = create_app(settings)
    app.dependency_overrides[get_settings] = lambda: settings
    return TestClient(app), app


def test_upload_analyze_by_id_history_and_delete_flow(tmp_path: Path) -> None:
    client, _ = _make_db_client(tmp_path)

    # 1. Upload resume
    pdf_bytes = _build_pdf_bytes(
        [
            "Asha Patel\n\nSkills\nPython, FastAPI, PostgreSQL, Docker\n\n"
            "Experience\nPython Backend Developer\n\nEducation\nB.E. Computer Science"
        ]
    )
    upload_resp = client.post(
        "/api/resume/upload",
        files={"file": ("asha.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_resp.status_code == 200
    upload_data = upload_resp.json()
    resume_id = upload_data["id"]
    assert upload_data["filename"] == "asha.pdf"
    assert "FastAPI" in upload_data["parsed_resume"]["sections"]["skills"]

    # 2. Analyze the stored resume by ID
    analyze_resp = client.post(
        f"/api/analyze/by-resume/{resume_id}",
        json={
            "job_description": "Need Python, FastAPI, PostgreSQL, AWS developer.",
            "use_mock_ai": True,
        },
    )
    assert analyze_resp.status_code == 200
    analysis_data = analyze_resp.json()
    analysis_id = analysis_data["analysis_id"]
    assert analysis_id is not None
    assert analysis_data["resume_id"] == resume_id

    # 3. List history
    history_resp = client.get("/api/history")
    assert history_resp.status_code == 200
    history_data = history_resp.json()
    assert history_data["total"] == 1
    assert history_data["items"][0]["id"] == analysis_id
    assert history_data["items"][0]["filename"] == "asha.pdf"

    # 4. Retrieve single analysis by ID
    detail_resp = client.get(f"/api/analysis/{analysis_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["id"] == analysis_id
    assert detail["filename"] == "asha.pdf"
    assert "FastAPI" in detail["matched_skills"]
    assert "AWS" in detail["missing_skills"]
    assert detail["scoring"]["overall_score"] == analysis_data["scoring"]["overall_score"]

    # 5. Delete analysis by ID
    del_resp = client.delete(f"/api/analysis/{analysis_id}")
    assert del_resp.status_code == 200
    assert del_resp.json() == {"deleted": True, "analysis_id": analysis_id}

    # 6. Confirm 404 after deletion
    assert client.get(f"/api/analysis/{analysis_id}").status_code == 404
    assert client.delete(f"/api/analysis/{analysis_id}").status_code == 404
    assert client.get("/api/history").json()["total"] == 0


def test_privacy_mode_disables_text_storage_and_save_result_opt_out(tmp_path: Path) -> None:
    client, app = _make_db_client(tmp_path, store_extracted_text=False)

    docx_bytes = _build_docx_bytes(paragraphs=["Skills", "Python, SQL"])
    upload_resp = client.post(
        "/api/resume/upload",
        files={
            "file": (
                "private.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert upload_resp.status_code == 200
    resume_id = upload_resp.json()["id"]

    # Verify extracted_text was NOT saved in SQLite
    with app.state.db_session_factory() as db:
        record = get_resume_record(db, resume_id)
        assert record is not None
        assert record.extracted_text == ""

    # Attempting by-resume analysis when text wasn't stored returns 422
    by_resume_resp = client.post(
        f"/api/analyze/by-resume/{resume_id}",
        json={"job_description": "Python SQL developer", "use_mock_ai": True},
    )
    assert by_resume_resp.status_code == 422

    # Ephemeral analysis with save_result=false creates no analysis row
    ephemeral_resp = client.post(
        "/api/analyze",
        files={
            "file": (
                "ephemeral.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
        data={
            "job_description": "Python SQL developer",
            "use_mock_ai": "true",
            "save_result": "false",
        },
    )
    assert ephemeral_resp.status_code == 200
    assert ephemeral_resp.json()["analysis_id"] is None
    assert client.get("/api/history").json()["total"] == 0


def test_missing_resume_id_returns_404_and_history_pagination(tmp_path: Path) -> None:
    client, _ = _make_db_client(tmp_path)

    assert (
        client.post(
            "/api/analyze/by-resume/999",
            json={"job_description": "Need Python", "use_mock_ai": True},
        ).status_code
        == 404
    )

    for idx in range(3):
        resp = client.post(
            "/api/analyze/text",
            json={
                "resume_text": f"Candidate {idx}: Python, FastAPI, SQL",
                "job_description": "Python FastAPI SQL",
                "use_mock_ai": True,
            },
        )
        assert resp.status_code == 200

    page1 = client.get("/api/history?limit=2&offset=0").json()
    page2 = client.get("/api/history?limit=2&offset=2").json()
    assert page1["total"] == 3
    assert len(page1["items"]) == 2
    assert len(page2["items"]) == 1
    # Newest first ordering
    assert page1["items"][0]["id"] > page1["items"][1]["id"] > page2["items"][0]["id"]
