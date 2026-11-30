"""Unit tests for Phase 2 resume validation, text extraction, and section detection."""

import io
from pathlib import Path

import docx
import pytest

from app.services.resume_parser import (
    CorruptedFileError,
    EmptyResumeTextError,
    extract_resume_text,
    extract_sections,
    extract_text_from_docx,
    extract_text_from_pdf,
    parse_resume,
    parse_resume_bytes,
)
from app.utils.file_validator import (
    EmptyFileError,
    FileTooLargeError,
    UnsupportedFileError,
    validate_resume_bytes,
)


def _escape_pdf_text(text: str) -> str:
    """Escape special characters in a PDF literal string."""
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_pdf_bytes(pages: list[str]) -> bytes:
    """Create a minimal valid multi-page PDF 1.4 byte stream in pure Python."""
    objects: list[bytes] = []

    # Object 1: Catalog, Object 2: Pages, Object 3: Font (Helvetica)
    page_obj_ids: list[int] = []
    content_obj_ids: list[int] = []
    next_id = 4
    for _ in pages:
        page_obj_ids.append(next_id)
        content_obj_ids.append(next_id + 1)
        next_id += 2

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>\nendobj\n".encode("ascii"))
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    for page_text, pid, cid in zip(pages, page_obj_ids, content_obj_ids):
        page_dict = (
            f"{pid} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {cid} 0 R >>\n"
            f"endobj\n"
        ).encode("ascii")
        objects.append(page_dict)

        stream_lines = ["BT", "/F1 12 Tf", "72 720 Td", "14 TL"]
        for line in page_text.splitlines():
            stream_lines.append(f"({_escape_pdf_text(line)}) Tj T*")
        stream_lines.append("ET")
        stream_bytes = "\n".join(stream_lines).encode("latin-1", errors="replace")

        content_obj = (
            f"{cid} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )
        objects.append(content_obj)

    buffer = io.BytesIO()
    buffer.write(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(buffer.tell())
        buffer.write(obj)

    xref_offset = buffer.tell()
    buffer.write(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    buffer.write(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        buffer.write(f"{offset:010d} 00000 n \n".encode("ascii"))

    buffer.write(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return buffer.getvalue()


def _build_docx_bytes(
    *,
    header_text: str = "",
    paragraphs: list[str] | None = None,
    table_rows: list[list[str]] | None = None,
    merge_first_row: bool = False,
) -> bytes:
    """Create an in-memory DOCX document with optional header, paragraphs, and table."""
    doc = docx.Document()
    if header_text:
        doc.sections[0].header.paragraphs[0].text = header_text
    for para in paragraphs or []:
        doc.add_paragraph(para)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
        if merge_first_row and len(table_rows[0]) > 1:
            table.cell(0, 0).merge(table.cell(0, 1))

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_parse_single_page_pdf_and_sections(tmp_path: Path) -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "Rahul Sharma\nrahul@example.com | +91-9876543210\n\n"
            "Summary\nBackend developer focused on Python APIs.\n\n"
            "Technical Skills\nPython, FastAPI, SQL, Docker\n\n"
            "Experience\nSoftware Engineer at Acme (2023-2025)\n\n"
            "Projects\nAI Resume Analyzer\n\n"
            "Education\nB.Tech Computer Science\n\n"
            "Certifications\nAWS Cloud Practitioner"
        ]
    )
    pdf_path = tmp_path / "resume.pdf"
    pdf_path.write_bytes(pdf_bytes)

    raw_text = extract_text_from_pdf(pdf_path)
    assert "Rahul Sharma" in raw_text
    assert "FastAPI" in raw_text

    parsed = parse_resume(pdf_path)
    assert parsed.file_type == "pdf"
    assert parsed.page_count == 1
    assert parsed.word_count > 0
    assert "Rahul Sharma" in parsed.sections.personal_details
    assert "Backend developer" in parsed.sections.summary
    assert "FastAPI" in parsed.sections.skills
    assert "Acme" in parsed.sections.experience
    assert "AI Resume Analyzer" in parsed.sections.projects
    assert "B.Tech Computer Science" in parsed.sections.education
    assert "AWS Cloud Practitioner" in parsed.sections.certifications


def test_parse_multipage_pdf_warns_on_blank_page() -> None:
    pdf_bytes = _build_pdf_bytes(["Jane Doe\nSkills\nPython, SQL", ""])
    parsed = parse_resume_bytes("jane.pdf", pdf_bytes)

    assert parsed.page_count == 2
    assert "Python, SQL" in parsed.sections.skills
    assert len(parsed.warnings) == 1
    assert "page(s) 2" in parsed.warnings[0]


def test_scanned_or_blank_pdf_raises_empty_resume_text_error() -> None:
    blank_pdf = _build_pdf_bytes(["", ""])
    with pytest.raises(EmptyResumeTextError, match="No readable text found in PDF"):
        parse_resume_bytes("scanned.pdf", blank_pdf)


def test_corrupted_pdf_raises_corrupted_file_error() -> None:
    corrupted = b"%PDF-1.4\nnot-actually-a-valid-pdf-body"
    with pytest.raises(CorruptedFileError):
        parse_resume_bytes("broken.pdf", corrupted)


def test_parse_docx_extracts_header_paragraphs_and_tables(tmp_path: Path) -> None:
    docx_bytes = _build_docx_bytes(
        header_text="Asha Patel | asha@example.com",
        paragraphs=[
            "Skills",
            "Python, Django, PostgreSQL",
            "Education",
        ],
        table_rows=[
            ["Degree", "Institution"],
            ["B.E. IT", "State University"],
        ],
    )
    docx_path = tmp_path / "asha.docx"
    docx_path.write_bytes(docx_bytes)

    text = extract_text_from_docx(docx_path)
    assert "Asha Patel" in text
    assert "Python, Django, PostgreSQL" in text
    assert "B.E. IT | State University" in text

    assert extract_resume_text(docx_path) == text

    parsed = parse_resume(docx_path)
    assert parsed.file_type == "docx"
    assert parsed.page_count is None
    assert "Asha Patel" in parsed.sections.personal_details
    assert "Django" in parsed.sections.skills
    assert "B.E. IT | State University" in parsed.sections.education


def test_docx_merged_cells_are_not_duplicated() -> None:
    docx_bytes = _build_docx_bytes(
        table_rows=[["Merged Title", ""], ["Python", "FastAPI"]],
        merge_first_row=True,
    )
    parsed = parse_resume_bytes("merged.docx", docx_bytes)
    first_line = parsed.raw_text.splitlines()[0]
    assert first_line == "Merged Title"
    assert "Python | FastAPI" in parsed.raw_text


def test_corrupted_docx_raises_corrupted_file_error() -> None:
    corrupted_zip = b"PK\x03\x04corrupted-docx-content"
    with pytest.raises(CorruptedFileError):
        parse_resume_bytes("broken.docx", corrupted_zip)


def test_file_validator_rejects_invalid_inputs() -> None:
    with pytest.raises(UnsupportedFileError):
        validate_resume_bytes("notes.txt", b"hello")

    with pytest.raises(EmptyFileError):
        validate_resume_bytes("empty.pdf", b"")

    with pytest.raises(FileTooLargeError):
        validate_resume_bytes("big.pdf", b"%PDF-" + b"a" * 100, max_size_bytes=50)

    with pytest.raises(UnsupportedFileError, match="valid PDF signature"):
        validate_resume_bytes("fake.pdf", b"Plain text pretending to be PDF")

    with pytest.raises(UnsupportedFileError, match="valid DOCX archive signature"):
        validate_resume_bytes("fake.docx", b"Plain text pretending to be DOCX")


def test_extract_sections_handles_colon_headings() -> None:
    text = (
        "Dev Kumar\ndev@example.com\n\n"
        "Summary:\nFull-stack engineer.\n\n"
        "Skills:\nPython, Docker\n"
    )
    sections = extract_sections(text)
    assert "Dev Kumar" in sections.personal_details
    assert sections.summary == "Full-stack engineer."
    assert sections.skills == "Python, Docker"
