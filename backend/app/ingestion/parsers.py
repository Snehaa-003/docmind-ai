"""Multi-format document parsers (PDF, DOCX, Markdown, UTF-8 TXT)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument

from app.core.exceptions import ValidationError

ALLOWED_EXTENSIONS: dict[str, set[str]] = {
    ".pdf": {"application/pdf"},
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/octet-stream",
    },
    ".txt": {"text/plain", "application/octet-stream"},
    ".md": {"text/markdown", "text/plain", "application/octet-stream"},
}

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True)
class ParsedSegment:
    """Logical text segment extracted from a document with location metadata."""

    content: str
    page_number: int | None = None
    section_title: str | None = None


@dataclass(frozen=True)
class ParsedDocument:
    """Extracted segments and document-level stats."""

    segments: list[ParsedSegment]
    page_count: int | None = None


def validate_upload_filename(filename: str) -> tuple[str, str]:
    """Sanitize filename and verify its extension is supported."""
    clean_name = Path(filename or "").name.strip()
    if not clean_name:
        raise ValidationError("Uploaded file must have a valid filename.")
    ext = Path(clean_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        supported = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValidationError(f"Unsupported file type '{ext}'. Supported types: {supported}")
    return clean_name, ext


def _decode_text_bytes(raw: bytes) -> str:
    """Decode text safely using UTF-8 first with clean fallback."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_txt(file_path: Path) -> ParsedDocument:
    text = _decode_text_bytes(file_path.read_bytes()).strip()
    if not text:
        return ParsedDocument(segments=[], page_count=None)
    return ParsedDocument(segments=[ParsedSegment(content=text)], page_count=None)


def parse_markdown(file_path: Path) -> ParsedDocument:
    text = _decode_text_bytes(file_path.read_bytes())
    segments: list[ParsedSegment] = []
    current_section: str | None = None
    buffer: list[str] = []
    in_code_fence = False

    def flush() -> None:
        joined = "\n".join(buffer).strip()
        if joined:
            segments.append(ParsedSegment(content=joined, section_title=current_section))
        buffer.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            buffer.append(line)
            continue

        if not in_code_fence:
            match = _HEADING_RE.match(line)
            if match:
                flush()
                current_section = match.group(2).strip()[:255]
                buffer.append(line)
                continue

        buffer.append(line)

    flush()
    return ParsedDocument(segments=segments, page_count=None)


def parse_pdf(file_path: Path) -> ParsedDocument:
    segments: list[ParsedSegment] = []
    with pymupdf.open(file_path) as pdf:
        page_count = len(pdf)
        for idx, page in enumerate(pdf, start=1):
            text = (page.get_text("text") or "").strip()
            if text:
                segments.append(ParsedSegment(content=text, page_number=idx))
    return ParsedDocument(segments=segments, page_count=page_count)


def parse_docx(file_path: Path) -> ParsedDocument:
    doc = DocxDocument(str(file_path))
    segments: list[ParsedSegment] = []
    current_section: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        joined = "\n\n".join(buffer).strip()
        if joined:
            segments.append(ParsedSegment(content=joined, section_title=current_section))
        buffer.clear()

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name if para.style else "") or ""
        if style_name.lower().startswith("heading"):
            flush()
            current_section = text[:255]
        buffer.append(text)

    for table in doc.tables:
        rows = []
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            buffer.append("\n".join(rows))

    flush()
    return ParsedDocument(segments=segments, page_count=None)


def parse_document(file_path: Path, ext: str | None = None) -> ParsedDocument:
    """Dispatch document parsing by file extension."""
    suffix = (ext or file_path.suffix).lower()
    if suffix == ".pdf":
        return parse_pdf(file_path)
    if suffix == ".docx":
        return parse_docx(file_path)
    if suffix == ".md":
        return parse_markdown(file_path)
    if suffix == ".txt":
        return parse_txt(file_path)
    raise ValidationError(f"Unsupported file extension: '{suffix}'")
