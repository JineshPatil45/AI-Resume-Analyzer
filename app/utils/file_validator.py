"""File validation helpers and custom exceptions for uploaded resumes."""

from pathlib import Path

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx"})
MAX_FILE_SIZE_BYTES: int = 5 * 1024 * 1024  # 5 MB

_PDF_MAGIC = b"%PDF-"
_ZIP_MAGIC = b"PK\x03\x04"


class ResumeValidationError(Exception):
    """Base exception for invalid uploaded resume files."""


class UnsupportedFileError(ResumeValidationError):
    """Raised when the file extension or signature is not PDF or DOCX."""


class FileTooLargeError(ResumeValidationError):
    """Raised when the file exceeds the configured maximum size."""


class EmptyFileError(ResumeValidationError):
    """Raised when the uploaded file contains zero bytes."""


def validate_file_extension(filename: str) -> str:
    """Validate and return the normalized lowercase extension (`.pdf` or `.docx`)."""
    if not filename or not filename.strip():
        raise UnsupportedFileError("Filename is missing.")

    ext = Path(filename.strip()).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise UnsupportedFileError(f"Unsupported file type '{ext or 'unknown'}'. Allowed: {allowed}.")
    return ext


def validate_file_size(size_bytes: int, max_size_bytes: int = MAX_FILE_SIZE_BYTES) -> None:
    """Ensure uploaded file is non-empty and within the maximum allowed byte size."""
    if size_bytes <= 0:
        raise EmptyFileError("Uploaded file is empty (0 bytes).")
    if size_bytes > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        raise FileTooLargeError(f"File size ({size_bytes} bytes) exceeds limit of {max_mb:.1f} MB.")


def validate_magic_bytes(extension: str, content: bytes) -> None:
    """Verify file header bytes match the declared extension to reject spoofed files."""
    if extension == ".pdf" and not content.lstrip().startswith(_PDF_MAGIC):
        raise UnsupportedFileError("File does not have a valid PDF signature.")
    if extension == ".docx" and not content.startswith(_ZIP_MAGIC):
        raise UnsupportedFileError("File does not have a valid DOCX archive signature.")


def validate_resume_bytes(
    filename: str,
    content: bytes,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> str:
    """Run extension, size, and magic-byte validation; return normalized file type (`pdf` or `docx`)."""
    ext = validate_file_extension(filename)
    validate_file_size(len(content), max_size_bytes=max_size_bytes)
    validate_magic_bytes(ext, content)
    return ext.lstrip(".")
