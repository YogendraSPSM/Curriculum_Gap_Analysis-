"""Structure-aware document chunker module using LangChain text splitters.

Splits extracted document pages into token-bounded chunks (approx 750 tokens,
150 overlap) with optional tokenizer awareness. Preserves section headings,
page numbers, and filters only empty or extraction noise chunks.
"""

from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from rag.document_utils import ExtractedDocument, PageContent


@dataclass
class CourseChunk:
    """Represents an indexed chunk with its textual content and source provenance."""
    chunk_id: str
    document_id: str
    course_id: str
    filename: str
    document_hash: str
    chunk_index: int
    page_number: Optional[int]
    section_heading: Optional[str]
    chunk_text: str
    token_count: int
    char_count: int
    is_pasted: bool = False
    embedding_provider: Optional[str] = None
    embedding_model: Optional[str] = None
    embedding_dimensions: Optional[int] = None


def _is_meaningless_noise(text: str) -> bool:
    """Detect whether a chunk is pure extraction noise (not legitimate short content)."""
    stripped = text.strip()
    if not stripped:
        return True
    # Standalone page number (e.g., "12", "- 4 -")
    if re.fullmatch(r"[-–—\s]*\d+[-–—\s]*", stripped):
        return True
    # Pure repeated separator dashes or symbols
    if re.fullmatch(r"[-=*_~#\.\s]{2,}", stripped):
        return True
    # Less than 3 alphabetic or numeric characters
    alnum_count = sum(1 for c in stripped if c.isalnum())
    if alnum_count < 3:
        return True
    return False


class CourseChunker:
    """Structure-aware recursive chunker with optional tokenizer-based length calculation."""

    def __init__(
        self,
        chunk_size: int = config.CHUNK_SIZE,
        chunk_overlap: int = config.CHUNK_OVERLAP,
        tokenizer = None
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer = tokenizer

        # Build tokenizer length function if tokenizer is available
        if self.tokenizer is not None:
            def token_length(text: str) -> int:
                return len(self.tokenizer.encode(text, add_special_tokens=False))
            self.length_function = token_length
        else:
            # Fallback estimation: approx 4 characters per token
            def approx_token_length(text: str) -> int:
                return max(1, len(text) // 4)
            self.length_function = approx_token_length

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=self.length_function,
            separators=[
                "\n\n# ",
                "\n\n## ",
                "\n\n### ",
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ]
        )

    def chunk_document(self, doc: ExtractedDocument) -> List[CourseChunk]:
        """Split an extracted document into structured CourseChunk records.

        Args:
            doc: ExtractedDocument containing pages and metadata.

        Returns:
            List of CourseChunk instances ready for embedding and indexing.
        """
        chunks: List[CourseChunk] = []
        global_chunk_idx = 0
        current_heading: Optional[str] = None

        for page in doc.pages:
            # If the page has an explicit heading, update current heading
            if page.headings:
                current_heading = page.headings[0]

            page_text = page.text.strip()
            if not page_text:
                continue

            raw_splits = self.splitter.split_text(page_text)

            for split_text in raw_splits:
                cleaned_split = split_text.strip()
                if _is_meaningless_noise(cleaned_split):
                    continue

                # Detect if the split begins with a heading
                lines = cleaned_split.splitlines()
                if lines and (lines[0].startswith(("#", "Chapter", "Unit", "Section")) or lines[0].isupper()):
                    if len(lines[0]) < 100:
                        current_heading = lines[0].strip("# ").strip()

                chunk_token_count = self.length_function(cleaned_split)
                chunk_id = f"{doc.document_id}_c{global_chunk_idx:04d}"

                chunk = CourseChunk(
                    chunk_id=chunk_id,
                    document_id=doc.document_id,
                    course_id=doc.course_id,
                    filename=doc.filename,
                    document_hash=doc.document_hash,
                    chunk_index=global_chunk_idx,
                    page_number=page.page_number,
                    section_heading=current_heading,
                    chunk_text=cleaned_split,
                    token_count=chunk_token_count,
                    char_count=len(cleaned_split),
                    is_pasted=doc.is_pasted
                )
                chunks.append(chunk)
                global_chunk_idx += 1

        return chunks

