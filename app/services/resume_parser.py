"""Resume parsing service for extracting text and sections from PDF and DOCX files."""

from __future__ import annotations

import io
import re
from pathlib import Path
from zipfile import BadZipFile

import docx
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.schemas.resume_schema import ParsedResume, ResumeSections
from app.utils.file_validator import (
    EmptyFileError,
    UnsupportedFileError,
    validate_resume_bytes,
)


class ResumeParsingError(Exception):
    """Base exception for errors during resume text extraction."""


class CorruptedFileError(ResumeParsingError):
    """Raised when a PDF or DOCX file cannot be opened or parsed."""


class EmptyResumeTextError(ResumeParsingError):
    """Raised when a valid file contains no extractable text (e.g., blank or scanned PDF)."""


# Ordered section heading patterns matched against standalone lines.
_SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "personal_details",
        re.compile(r"^(personal\s+details|contact(\s+info(rmation)?)?)$", re.IGNORECASE),
    ),
    (
        "summary",
        re.compile(
            r"^(professional\s+summary|career\s+summary|executive\s+summary|summary|profile|about(\s+me)?|objective|career\s+objective)$",
            re.IGNORECASE,
        ),
    ),
    (
        "skills",
        re.compile(
            r"^(technical\s+skills|core\s+skills|key\s+skills|skills(\s*&\s*tools)?|technologies|tech\s+stack|competencies)$",
            re.IGNORECASE,
        ),
    ),
    (
        "experience",
        re.compile(
            r"^(work\s+experience|professional\s+experience|employment(\s+history)?|experience|internships?)$",
            re.IGNORECASE,
        ),
    ),
    (
        "projects",
        re.compile(
            r"^(key\s+projects|academic\s+projects|personal\s+projects|selected\s+projects|projects)$",
            re.IGNORECASE,
        ),
    ),
    (
        "education",
        re.compile(
            r"^(education|educational\s+qualifications|academic\s+background|academics|qualifications)$",
            re.IGNORECASE,
        ),
    ),
    (
        "certifications",
        re.compile(
            r"^(certifications?(\s*&\s*licenses)?|licenses?(\s*&\s*certifications?)?|courses(\s*&\s*certifications?)?|achievements|awards)$",
            re.IGNORECASE,
        ),
    ),
]


def _normalize_text(text: str) -> str:
    """Clean line endings, strip trailing whitespace, and collapse excessive blank lines."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _extract_table_lines(table: Table) -> list[str]:
    """Extract table rows as pipe-separated lines while skipping duplicate merged cells."""
    lines: list[str] = []
    for row in table.rows:
        seen_cells: set[int] = set()
        cell_texts: list[str] = []
        for cell in row.cells:
            cell_id = id(cell._tc)
            if cell_id in seen_cells:
                continue
            seen_cells.add(cell_id)
            value = " ".join(part.strip() for part in cell.text.splitlines() if part.strip())
            if value:
                cell_texts.append(value)
        if cell_texts:
            lines.append(" | ".join(cell_texts))
    return lines


def _extract_docx_header_footer_lines(doc: DocxDocument) -> tuple[list[str], list[str]]:
    """Collect unique non-empty lines from DOCX section headers and footers."""
    header_lines: list[str] = []
    footer_lines: list[str] = []
    seen_header: set[str] = set()
    seen_footer: set[str] = set()

    for section in doc.sections:
        for para in section.header.paragraphs:
            text = para.text.strip()
            if text and text not in seen_header:
                seen_header.add(text)
                header_lines.append(text)
        for table in section.header.tables:
            for line in _extract_table_lines(table):
                if line not in seen_header:
                    seen_header.add(line)
                    header_lines.append(line)

        for para in section.footer.paragraphs:
            text = para.text.strip()
            if text and text not in seen_footer:
                seen_footer.add(text)
                footer_lines.append(text)
        for table in section.footer.tables:
            for line in _extract_table_lines(table):
                if line not in seen_footer:
                    seen_footer.add(line)
                    footer_lines.append(line)

    return header_lines, footer_lines


def _extract_pdf_from_bytes(content: bytes) -> tuple[str, int, list[str]]:
    """Extract normalized text, page count, and warnings from PDF bytes."""
    if not content:
        raise EmptyFileError("Uploaded PDF file is empty (0 bytes).")

    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            try:
                if reader.decrypt("") == 0:
                    raise CorruptedFileError("PDF is password-protected and cannot be parsed.")
            except CorruptedFileError:
                raise
            except Exception as exc:
                raise CorruptedFileError(f"Unable to decrypt PDF file: {exc}") from exc
    except CorruptedFileError:
        raise
    except (PdfReadError, Exception) as exc:
        raise CorruptedFileError(f"Unable to open PDF file: {exc}") from exc

    warnings: list[str] = []
    pages_text: list[str] = []

    page_count = len(reader.pages)
    if page_count == 0:
        raise EmptyResumeTextError("PDF contains zero pages.")

    empty_pages: list[int] = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception as exc:
            raise CorruptedFileError(f"Failed to read page {idx} of PDF: {exc}") from exc

        if text:
            pages_text.append(text)
        else:
            empty_pages.append(idx)

    if empty_pages and pages_text:
        warnings.append(
            f"No text found on page(s) {', '.join(map(str, empty_pages))}; they may contain scanned images."
        )

    combined = _normalize_text("\n\n".join(pages_text))
    if not combined:
        raise EmptyResumeTextError(
            "No readable text found in PDF. If this is a scanned/image-only PDF, OCR is not yet supported."
        )

    return combined, page_count, warnings


def _extract_docx_from_bytes(content: bytes) -> str:
    """Extract normalized text from DOCX bytes, preserving body order, tables, and headers."""
    if not content:
        raise EmptyFileError("Uploaded DOCX file is empty (0 bytes).")

    try:
        doc = docx.Document(io.BytesIO(content))
    except (BadZipFile, ValueError, KeyError, Exception) as exc:
        raise CorruptedFileError(f"Unable to open DOCX file: {exc}") from exc

    header_lines, footer_lines = _extract_docx_header_footer_lines(doc)
    body_lines: list[str] = []

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if text:
                body_lines.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            body_lines.extend(_extract_table_lines(table))

    all_lines = header_lines + body_lines + footer_lines
    combined = _normalize_text("\n".join(all_lines))
    if not combined:
        raise EmptyResumeTextError("No readable text found in DOCX document.")

    return combined


def extract_text_from_pdf(file_path: str | Path) -> str:
    """Read a PDF file from disk and return its extracted plain text."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")
    text, _, _ = _extract_pdf_from_bytes(path.read_bytes())
    return text


def extract_text_from_docx(file_path: str | Path) -> str:
    """Read a DOCX file from disk and return its extracted plain text."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"DOCX file not found: {path}")
    return _extract_docx_from_bytes(path.read_bytes())


def extract_resume_text(file_path: str | Path) -> str:
    """Extract plain text from either a PDF or DOCX resume file on disk."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Resume file not found: {path}")

    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    if ext == ".docx":
        return extract_text_from_docx(path)
    raise UnsupportedFileError(f"Unsupported resume format '{ext or 'unknown'}'. Expected .pdf or .docx.")


def _match_section_heading(line: str) -> str | None:
    """Return canonical section name if a line looks like a resume section heading."""
    candidate = re.sub(r"[:\-\u2013\u2014]+$", "", line.strip()).strip()
    if not candidate or len(candidate) > 45:
        return None
    for section_name, pattern in _SECTION_PATTERNS:
        if pattern.match(candidate):
            return section_name
    return None


def extract_sections(raw_text: str) -> ResumeSections:
    """Split extracted resume text into structured sections using heading detection."""
    buckets: dict[str, list[str]] = {
        "personal_details": [],
        "summary": [],
        "education": [],
        "skills": [],
        "experience": [],
        "projects": [],
        "certifications": [],
        "other": [],
    }

    current_section = "personal_details"
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            if buckets[current_section] and buckets[current_section][-1] != "":
                buckets[current_section].append("")
            continue

        matched = _match_section_heading(stripped)
        if matched:
            current_section = matched
            continue

        buckets[current_section].append(stripped)

    return ResumeSections(**{key: _normalize_text("\n".join(lines)) for key, lines in buckets.items()})


def parse_resume_bytes(filename: str, content: bytes) -> ParsedResume:
    """Validate uploaded resume bytes, extract text, and detect structured sections."""
    file_type = validate_resume_bytes(filename, content)

    warnings: list[str] = []
    page_count: int | None = None

    if file_type == "pdf":
        raw_text, page_count, warnings = _extract_pdf_from_bytes(content)
    else:
        raw_text = _extract_docx_from_bytes(content)

    sections = extract_sections(raw_text)
    return ParsedResume(
        filename=Path(filename).name,
        file_type=file_type,
        page_count=page_count,
        raw_text=raw_text,
        sections=sections,
        char_count=len(raw_text),
        word_count=len(raw_text.split()),
        warnings=warnings,
    )


def parse_resume(file_path: str | Path) -> ParsedResume:
    """Read a resume file from disk and return a structured `ParsedResume` object."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Resume file not found: {path}")
    return parse_resume_bytes(filename=path.name, content=path.read_bytes())
