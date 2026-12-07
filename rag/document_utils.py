"""Document extraction and text processing module using PyMuPDF and python-docx.

Extracts text from PDFs (page-by-page), Word (.docx) documents (preserving
paragraphs, headings, and tables without inventing page numbers), plain text,
and pasted text strings. Provides page-relative header/footer repetition
detection, scanned PDF detection, and document SHA-256 hashing.
"""

from __future__ import annotations
import hashlib
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union
import pymupdf  # Modern PyMuPDF import

import config


class ScannedDocumentException(Exception):
    """Raised when a PDF has insufficient extractable text and requires OCR."""
    pass


class CorruptDocumentException(ValueError):
    """Raised when a document file is corrupt or fails format validation."""
    pass


@dataclass
class PageContent:
    """Represents text extracted from a document page or logical section."""
    page_number: Optional[int]  # 1-indexed for PDFs; None for DOCX/non-paginated sources
    text: str
    headings: List[str] = field(default_factory=list)


@dataclass
class ExtractedDocument:
    """Represents a complete extracted document with metadata."""
    document_id: str
    course_id: str
    filename: str
    document_hash: str
    pages: List[PageContent]
    raw_char_count: int
    is_pasted: bool = False


def compute_sha256(content: Union[str, bytes]) -> str:
    """Compute SHA-256 hexadecimal digest for raw content."""
    if isinstance(content, str):
        content = content.encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def _build_deterministic_document_id(course_id: str, filename: str) -> str:
    """Build a content-independent, course-scoped document ID for safe version tracking."""
    stem = Path(filename).stem
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")[:40] or "doc"
    identity_hash = compute_sha256(f"{course_id.strip()}::{filename.strip()}")[:8]
    return f"doc_{slug}_{identity_hash}"


def normalize_whitespace(text: str) -> str:
    """Clean superfluous whitespace while preserving paragraph breaks."""
    # Replace non-breaking spaces
    text = text.replace("\xa0", " ")
    # Replace carriage returns
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse multiple blank lines to double newlines (paragraphs)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip trailing whitespace and collapse consecutive spaces on each line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def _is_scanned_pdf(doc: pymupdf.Document, pages_text: List[str]) -> bool:
    """Detect whether a document contains mostly images without extractable text."""
    total_pages = len(doc)
    if total_pages == 0:
        return False

    total_chars = sum(len(txt.strip()) for txt in pages_text)
    avg_chars = total_chars / total_pages

    # Check if images exist on pages that have very few characters
    has_images = any(len(page.get_images()) > 0 for page in doc)

    return (avg_chars < config.MIN_CHARS_PER_PAGE_THRESHOLD) and has_images


def _detect_repeated_margin_blocks(
    doc: pymupdf.Document,
    header_max_rel_y: float = config.HEADER_MAX_RELATIVE_Y,
    footer_min_rel_y: float = config.FOOTER_MIN_RELATIVE_Y,
    repetition_thresh: float = config.REPETITION_THRESHOLD
) -> set[str]:
    """Detect text blocks appearing at relative top or bottom margins across multiple pages."""
    total_pages = len(doc)
    if total_pages <= 2:
        return set()

    candidate_counts: dict[str, int] = {}

    for page in doc:
        page_height = page.rect.height
        if page_height <= 0:
            continue

        # Extract blocks with bounding boxes: (x0, y0, x1, y1, text, block_no, block_type)
        blocks = page.get_text("blocks")
        for b in blocks:
            # block_type 0 is text
            if len(b) >= 5 and b[6] == 0:
                y0 = b[1]
                block_text = b[4].strip()
                if not block_text:
                    continue

                rel_y = y0 / page_height
                if rel_y <= header_max_rel_y or rel_y >= footer_min_rel_y:
                    # Normalize text slightly for comparison (remove exact page number digits)
                    normalized = re.sub(r"\b\d+\b", "{num}", block_text).lower()
                    candidate_counts[normalized] = candidate_counts.get(normalized, 0) + 1

    # Text repeated across >= repetition_thresh of pages is considered running header/footer
    cutoff = int(total_pages * repetition_thresh)
    repeated = {k for k, count in candidate_counts.items() if count >= max(2, cutoff)}
    return repeated


def extract_docx_text_and_headings(
    file_bytes: bytes,
    filename: str = "document.docx",
) -> Tuple[str, List[str]]:
    """Validate and extract text, headings, and tables from a .docx payload."""
    if not file_bytes:
        raise ValueError(f"Word document '{filename}' is empty (0 bytes).")

    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
            if "word/document.xml" not in zf.namelist():
                raise CorruptDocumentException(
                    f"Word document '{filename}' is invalid or missing document content."
                )
    except CorruptDocumentException:
        raise
    except (zipfile.BadZipFile, OSError) as exc:
        raise CorruptDocumentException(
            f"Word document '{filename}' is corrupt or not a valid .docx archive."
        ) from exc

    try:
        from docx import Document
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        doc = Document(io.BytesIO(file_bytes))
    except Exception as exc:
        raise CorruptDocumentException(
            f"Failed to read Word document '{filename}'. File may be corrupt or encrypted."
        ) from exc

    blocks: List[str] = []
    headings: List[str] = []

    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = normalize_whitespace(para.text)
            if not text:
                continue
            style_name = (para.style.name or "").strip().lower() if para.style is not None else ""
            if style_name.startswith("heading") or style_name in {"title", "subtitle"}:
                headings.append(text)
            blocks.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            row_lines: List[str] = []
            for row in table.rows:
                seen_tc = set()
                cell_texts: List[str] = []
                for cell in row.cells:
                    if cell._tc in seen_tc:
                        continue
                    seen_tc.add(cell._tc)
                    cleaned_cell = " ".join(normalize_whitespace(cell.text).splitlines()).strip()
                    if cleaned_cell:
                        cell_texts.append(cleaned_cell)
                if cell_texts:
                    row_lines.append(" | ".join(cell_texts))
            if row_lines:
                blocks.append("\n".join(row_lines))

    full_text = normalize_whitespace("\n\n".join(blocks))
    if not full_text:
        raise ValueError(f"Word document '{filename}' contains no extractable text.")

    return full_text, headings


def extract_document_content(
    source: Union[str, Path],
    course_id: str,
    document_id: Optional[str] = None,
    filename: Optional[str] = None,
    is_pasted: bool = False
) -> ExtractedDocument:
    """Extract text and metadata from a PDF, DOCX, text file path, or pasted text.

    Args:
        source: File path (Path/str) or raw pasted text string.
        course_id: The ID of the course this document belongs to.
        document_id: Optional unique identifier. Defaults to hash-based ID.
        filename: Optional display name for the document.
        is_pasted: True if source is a raw text string.

    Returns:
        ExtractedDocument instance.

    Raises:
        FileNotFoundError: If file path does not exist.
        ScannedDocumentException: If PDF is an image-only scanned document.
        CorruptDocumentException: If document is corrupt or invalid format.
        ValueError: If empty content is provided.
    """
    if not course_id or not str(course_id).strip():
        raise ValueError("course_id is required for document extraction.")
    normalized_course_id = str(course_id).strip()

    if is_pasted:
        raw_text = str(source).strip()
        if not raw_text:
            raise ValueError("Pasted text cannot be empty.")

        doc_hash = compute_sha256(raw_text)
        assigned_filename = filename or "pasted_text_content.txt"
        assigned_doc_id = document_id or _build_deterministic_document_id(
            normalized_course_id, assigned_filename
        )

        cleaned_text = normalize_whitespace(raw_text)
        page = PageContent(page_number=1, text=cleaned_text, headings=[])

        return ExtractedDocument(
            document_id=assigned_doc_id,
            course_id=normalized_course_id,
            filename=assigned_filename,
            document_hash=doc_hash,
            pages=[page],
            raw_char_count=len(cleaned_text),
            is_pasted=True
        )

    # Process File Path (.pdf, .docx, .txt, .md)
    file_path = Path(source).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"Document file not found at: {file_path}")

    file_bytes = file_path.read_bytes()
    if len(file_bytes) == 0:
        raise ValueError(f"Document file is empty: {file_path}")

    doc_hash = compute_sha256(file_bytes)
    assigned_filename = filename or file_path.name
    assigned_doc_id = document_id or _build_deterministic_document_id(
        normalized_course_id, assigned_filename
    )

    ext = file_path.suffix.lower()
    if ext == ".docx":
        cleaned_text, headings = extract_docx_text_and_headings(
            file_bytes=file_bytes,
            filename=assigned_filename,
        )
        return ExtractedDocument(
            document_id=assigned_doc_id,
            course_id=normalized_course_id,
            filename=assigned_filename,
            document_hash=doc_hash,
            pages=[PageContent(page_number=None, text=cleaned_text, headings=headings)],
            raw_char_count=len(cleaned_text),
            is_pasted=False,
        )

    if ext in {".txt", ".md"}:
        cleaned_text = normalize_whitespace(file_bytes.decode("utf-8", errors="replace"))
        if not cleaned_text:
            raise ValueError(f"Text file '{assigned_filename}' contains no extractable text.")
        return ExtractedDocument(
            document_id=assigned_doc_id,
            course_id=normalized_course_id,
            filename=assigned_filename,
            document_hash=doc_hash,
            pages=[PageContent(page_number=None, text=cleaned_text, headings=[])],
            raw_char_count=len(cleaned_text),
            is_pasted=False,
        )

    # Process PDF File (existing PyMuPDF pipeline preserved unchanged)
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    try:
        if len(doc) == 0:
            raise ValueError(f"PDF has 0 pages: {file_path}")

        raw_pages_text = [page.get_text("text") for page in doc]

        # Check for scanned PDF
        if _is_scanned_pdf(doc, raw_pages_text):
            raise ScannedDocumentException(
                f"PDF '{assigned_filename}' appears to be a scanned document with no extractable text. "
                "OCR is required but outside Phase 1 scope."
            )

        # Detect repeated margin blocks (headers/footers)
        repeated_margin_blocks = _detect_repeated_margin_blocks(doc)

        extracted_pages: List[PageContent] = []
        total_chars = 0

        for page_idx, page in enumerate(doc, start=1):
            page_height = page.rect.height
            blocks = page.get_text("blocks")

            cleaned_blocks: List[str] = []
            page_headings: List[str] = []

            for b in blocks:
                if len(b) >= 5 and b[6] == 0:  # Text block
                    y0 = b[1]
                    block_text = b[4].strip()
                    if not block_text:
                        continue

                    rel_y = y0 / page_height if page_height > 0 else 0.5
                    normalized = re.sub(r"\b\d+\b", "{num}", block_text).lower()

                    # Remove if it matches repeated header/footer in margin
                    if (rel_y <= config.HEADER_MAX_RELATIVE_Y or rel_y >= config.FOOTER_MIN_RELATIVE_Y):
                        if normalized in repeated_margin_blocks:
                            continue

                    # Check if block looks like a heading (e.g. short line, capitalized, or starts with Chapter/Unit/#)
                    if len(block_text.splitlines()) <= 2 and len(block_text) < 120:
                        if re.match(r"^(Chapter|Unit|Section|\d+\.|\#+)\s+", block_text, re.IGNORECASE) or block_text.isupper():
                            page_headings.append(block_text)

                    cleaned_blocks.append(block_text)

            page_text = normalize_whitespace("\n\n".join(cleaned_blocks))
            extracted_pages.append(
                PageContent(page_number=page_idx, text=page_text, headings=page_headings)
            )
            total_chars += len(page_text)

        return ExtractedDocument(
            document_id=assigned_doc_id,
            course_id=normalized_course_id,
            filename=assigned_filename,
            document_hash=doc_hash,
            pages=extracted_pages,
            raw_char_count=total_chars,
            is_pasted=False
        )
    finally:
        doc.close()

