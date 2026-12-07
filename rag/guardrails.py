"""Phase 2 Guardrails and Validation Layer for Atlas Project 8.

Implements deterministic Python and Pydantic validation:
1. Input validation (course content, standards documents, scanned PDF detection).
2. Request and scope validation (curriculum gap analysis boundaries without LLM).
3. Retrieval relevance validation (dense similarity signal vs provisional 0.40 threshold,
   exact standard ID / keyword fallback, sparse rank 1 insufficiency rejection,
   and NO_RELEVANT_EVIDENCE_FOUND sentinel).
4. Evidence and provenance validation (strict document_version, page_number for PDFs,
   chunk integrity, and non-proof invariants).
5. Error handling (clean user messages, internal diagnostic logging).
"""

from __future__ import annotations
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union
from pydantic import BaseModel, ConfigDict, Field
import pymupdf

import config
from rag.document_utils import (
    CorruptDocumentException,
    ScannedDocumentException,
    _is_scanned_pdf,
    compute_sha256,
    extract_docx_text_and_headings,
)
from rag.standards_parser import StandardRecord, StandardsParseResult, STANDARD_ID_PATTERNS

logger = logging.getLogger(__name__)


class GuardrailResult(BaseModel):
    """Standardized response container for all Phase 2 guardrail validations."""
    is_valid: bool = Field(description="True if validation passed; False otherwise")
    status: str = Field(description="Status code: PASSED, REJECTED, OUT_OF_SCOPE, NO_RELEVANT_EVIDENCE_FOUND, etc.")
    data: Optional[Any] = Field(default=None, description="Validated payload, records, or filtered candidate list")
    error_message: Optional[str] = Field(default=None, description="User-safe error description when is_valid is False")
    details: Dict[str, Any] = Field(default_factory=dict, description="Internal diagnostic details or metrics")

    model_config = ConfigDict(arbitrary_types_allowed=True)


# ============================================================================
# A. Input Validation
# ============================================================================

SUPPORTED_FILE_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def validate_course_input(
    source: Union[str, Path],
    filename: Optional[str] = None,
    is_pasted: bool = False
) -> GuardrailResult:
    """Validate course input content or file path before extraction/indexing.

    Checks:
    - Empty or whitespace-only input
    - File existence and non-zero size
    - Supported extensions (.pdf, .txt, .md)
    - Image-only scanned PDF detection with user-friendly error
    """
    if source is None:
        return GuardrailResult(
            is_valid=False,
            status="REJECTED",
            error_message="Course content input cannot be null or None."
        )

    if is_pasted:
        raw_text = str(source).strip()
        if not raw_text:
            return GuardrailResult(
                is_valid=False,
                status="REJECTED",
                error_message="Pasted course text cannot be empty or whitespace-only."
            )
        return GuardrailResult(
            is_valid=True,
            status="PASSED",
            data={"char_count": len(raw_text), "is_pasted": True, "filename": filename or "pasted_text.txt"}
        )

    # Path-based file input
    file_path = Path(source).resolve()
    if not file_path.exists():
        return GuardrailResult(
            is_valid=False,
            status="REJECTED",
            error_message=f"Course document file not found at: {file_path}"
        )

    if file_path.is_dir():
        return GuardrailResult(
            is_valid=False,
            status="REJECTED",
            error_message=f"Provided path is a directory, not a document file: {file_path}"
        )

    if file_path.stat().st_size == 0:
        return GuardrailResult(
            is_valid=False,
            status="REJECTED",
            error_message=f"Course document file is empty (0 bytes): {file_path.name}"
        )

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_FILE_EXTENSIONS:
        return GuardrailResult(
            is_valid=False,
            status="REJECTED",
            error_message=(
                f"Unsupported file format '{ext}'. "
                f"Supported formats are: {', '.join(sorted(SUPPORTED_FILE_EXTENSIONS))}"
            )
        )

    # Scanned PDF check for PDF documents
    if ext == ".pdf":
        try:
            doc = pymupdf.open(str(file_path))
            try:
                if len(doc) == 0:
                    return GuardrailResult(
                        is_valid=False,
                        status="REJECTED",
                        error_message=f"PDF document contains 0 pages: {file_path.name}"
                    )
                raw_pages_text = [page.get_text("text") for page in doc]
                if _is_scanned_pdf(doc, raw_pages_text):
                    return GuardrailResult(
                        is_valid=False,
                        status="SCANNED_DOCUMENT_ERROR",
                        error_message=(
                            f"Document '{file_path.name}' appears to be a scanned image with no extractable text. "
                            "OCR is required to process this file."
                        ),
                        details={"file": str(file_path), "page_count": len(doc)}
                    )
            finally:
                doc.close()
        except Exception as e:
            logger.warning(f"Error inspecting PDF '{file_path}': {e}")
            return GuardrailResult(
                is_valid=False,
                status="CORRUPT_DOCUMENT_ERROR",
                error_message=f"Failed to read PDF document '{file_path.name}'. File may be corrupt or encrypted.",
                details={"technical_error": str(e)}
            )

    # Structural and non-empty text validation for Word (.docx) documents
    if ext == ".docx":
        try:
            extract_docx_text_and_headings(
                file_bytes=file_path.read_bytes(),
                filename=filename or file_path.name,
            )
        except CorruptDocumentException as e:
            logger.warning(f"Corrupt DOCX '{file_path}': {e}")
            return GuardrailResult(
                is_valid=False,
                status="CORRUPT_DOCUMENT_ERROR",
                error_message=str(e),
                details={"technical_error": str(e)},
            )
        except ValueError as e:
            logger.warning(f"Empty or unreadable DOCX '{file_path}': {e}")
            return GuardrailResult(
                is_valid=False,
                status="EMPTY_DOCUMENT_ERROR",
                error_message=str(e),
                details={"technical_error": str(e)},
            )

    return GuardrailResult(
        is_valid=True,
        status="PASSED",
        data={"file_path": str(file_path), "extension": ext, "size_bytes": file_path.stat().st_size}
    )


def validate_standards_input(
    standards: Union[List[StandardRecord], StandardsParseResult, str, Path],
    filename: Optional[str] = None
) -> GuardrailResult:
    """Validate standards input or parsed standard records.

    Enforces:
    - Standards list is non-empty.
    - Each record has non-empty description, valid deterministic record_id, and source_document.
    - Preserves distinction between official standard_id and internal record_id.
    - Never invents synthetic standard IDs.
    """
    record_list: List[StandardRecord] = []

    if isinstance(standards, StandardsParseResult):
        record_list = standards.standards
    elif isinstance(standards, list):
        record_list = standards
    elif isinstance(standards, (str, Path)):
        # Validate raw source before parsing
        src_res = validate_course_input(standards, filename=filename, is_pasted=isinstance(standards, str) and not Path(str(standards)).exists())
        if not src_res.is_valid:
            return src_res
        return GuardrailResult(is_valid=True, status="PASSED", data=standards)
    else:
        return GuardrailResult(
            is_valid=False,
            status="REJECTED",
            error_message="Invalid standards object provided. Expected List[StandardRecord] or StandardsParseResult."
        )

    if not record_list:
        return GuardrailResult(
            is_valid=False,
            status="REJECTED",
            error_message="No valid standards records found in the provided standards input."
        )

    for idx, rec in enumerate(record_list):
        if not isinstance(rec, StandardRecord):
            return GuardrailResult(
                is_valid=False,
                status="REJECTED",
                error_message=f"Item at index {idx} is not a valid StandardRecord instance."
            )
        if not rec.description or not rec.description.strip():
            return GuardrailResult(
                is_valid=False,
                status="REJECTED",
                error_message=f"Standard record at index {idx} has an empty description."
            )
        if not rec.record_id or not rec.record_id.strip():
            return GuardrailResult(
                is_valid=False,
                status="REJECTED",
                error_message=f"Standard record at index {idx} is missing a valid internal record_id."
            )
        if not rec.source_document or not rec.source_document.strip():
            return GuardrailResult(
                is_valid=False,
                status="REJECTED",
                error_message=f"Standard record at index {idx} is missing source_document provenance."
            )

    return GuardrailResult(
        is_valid=True,
        status="PASSED",
        data=record_list,
        details={"total_standards": len(record_list)}
    )


# ============================================================================
# B. Request and Scope Validation
# ============================================================================

def validate_comparison_scope(
    course_id: Optional[str],
    standards: Optional[Union[List[StandardRecord], StandardsParseResult]],
    requested_action: str = "curriculum_gap_analysis"
) -> GuardrailResult:
    """Ensure the operation is strictly limited to curriculum gap analysis.

    Purely deterministic Python validation (no LLM).
    """
    if requested_action not in config.ALLOWED_SCOPE_ACTIONS:
        return GuardrailResult(
            is_valid=False,
            status="OUT_OF_SCOPE",
            error_message=(
                f"Action '{requested_action}' is outside allowed curriculum gap analysis scope. "
                f"Allowed actions: {', '.join(config.ALLOWED_SCOPE_ACTIONS)}"
            )
        )

    if not course_id or not str(course_id).strip():
        return GuardrailResult(
            is_valid=False,
            status="MISSING_INPUT",
            error_message="Missing required course identifier (course_id). Course content must be indexed."
        )

    if standards is None:
        return GuardrailResult(
            is_valid=False,
            status="MISSING_INPUT",
            error_message="Missing target educational standards. Comparison requires target standards."
        )

    std_val = validate_standards_input(standards)
    if not std_val.is_valid:
        return std_val

    return GuardrailResult(
        is_valid=True,
        status="PASSED",
        data={
            "course_id": course_id,
            "action": requested_action,
            "standards_count": len(std_val.data)
        }
    )


# ============================================================================
# C. Evidence Provenance Validation
# ============================================================================

def validate_evidence_provenance(candidate: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """Validate that a retrieved chunk possesses all required source provenance metadata.

    Enforces:
    - course_id, document_id, document_version, filename, chunk_id
    - chunk_text length >= MIN_CHUNK_TEXT_LENGTH
    - For PDF files: genuine 1-indexed page_number (page_number >= 1)
    - For pasted text: page_number may be 1 or None (does not invent artificial page numbers)
    """
    payload = candidate.get("payload")
    if not payload or not isinstance(payload, dict):
        return False, "Missing or invalid payload dictionary."

    # Essential identifiers
    course_id = payload.get("course_id")
    if not course_id or not str(course_id).strip():
        return False, "Missing 'course_id' in evidence metadata."

    document_id = payload.get("document_id")
    if not document_id or not str(document_id).strip():
        return False, "Missing 'document_id' in evidence metadata."

    document_version = payload.get("document_version")
    if document_version is None or not isinstance(document_version, int) or document_version < 1:
        return False, f"Invalid or missing 'document_version' ({document_version}) in evidence metadata."

    filename = payload.get("filename")
    if not filename or not str(filename).strip():
        return False, "Missing 'filename' in evidence metadata."

    chunk_id = payload.get("chunk_id")
    if not chunk_id or not str(chunk_id).strip():
        return False, "Missing 'chunk_id' in evidence metadata."

    chunk_text = payload.get("chunk_text", "")
    if not chunk_text or len(chunk_text.strip()) < config.MIN_CHUNK_TEXT_LENGTH:
        return False, f"Chunk text is missing or below minimum length ({config.MIN_CHUNK_TEXT_LENGTH} chars)."

    # Page number validation based on source type
    page_number = payload.get("page_number")
    is_pdf = str(filename).lower().endswith(".pdf")
    is_pasted = payload.get("is_pasted", False) or str(filename).startswith("pasted_text_")

    if is_pdf and not is_pasted:
        if page_number is None or not isinstance(page_number, int) or page_number < 1:
            return False, f"PDF evidence requires a genuine 1-indexed page number (got: {page_number})."
    else:
        # Pasted text: preserve available page_number (1 or None), do not invent fake page numbers
        if page_number is not None and (not isinstance(page_number, int) or page_number < 1):
            return False, f"Invalid page number value: {page_number}"

    return True, None


# ============================================================================
# D. Retrieval Relevance Validation (CRITICAL)
# ============================================================================

COMMON_STOP_WORDS = {
    "a", "an", "the", "and", "or", "in", "on", "at", "to", "for", "with",
    "by", "of", "from", "as", "is", "are", "was", "were", "be", "been",
    "that", "this", "these", "those", "can", "will", "would", "should",
    "have", "has", "had", "using", "into", "their", "such", "than",
    "e.g", "i.e", "context", "same", "different", "more", "less", "where",
    "when", "what", "which", "who", "whom", "how", "all", "each", "every",
    "both", "through", "about", "above", "below", "between", "under", "after"
}

GENERIC_INSTRUCTIONAL_WORDS = {
    "understand", "recognize", "identify", "describe", "explain", "demonstrate",
    "apply", "analyze", "evaluate", "compare", "contrast", "determine",
    "students", "student", "standard", "standards", "grade", "level",
    "including", "related", "concepts", "concept", "skills", "skill"
}


def _extract_significant_terms(text: str) -> List[str]:
    """Extract distinct significant keyword tokens (len >= 4, non-stopword)."""
    words = re.findall(r"\b[A-Za-z]{4,}\b", text.lower())
    seen = set()
    result = []
    for w in words:
        if w not in COMMON_STOP_WORDS and w not in seen:
            seen.add(w)
            result.append(w)
    return result


def _extract_significant_phrases(text: str) -> List[str]:
    """Dynamically extract contiguous 2-word domain phrases from standard/query text."""
    tokens = re.findall(r"\b[A-Za-z]+\b", text.lower())
    excluded = COMMON_STOP_WORDS | GENERIC_INSTRUCTIONAL_WORDS
    seen = set()
    phrases: List[str] = []
    for idx in range(len(tokens) - 1):
        w1, w2 = tokens[idx], tokens[idx + 1]
        if len(w1) >= 4 and len(w2) >= 4 and w1 not in excluded and w2 not in excluded:
            phrase = f"{w1} {w2}"
            if phrase not in seen:
                seen.add(phrase)
                phrases.append(phrase)
    return phrases


def _extract_identifier_from_query(query: str) -> Optional[str]:
    """Extract standard ID pattern from query string if present."""
    for pattern in STANDARD_ID_PATTERNS:
        m = pattern.search(query)
        if m:
            return m.group("id")
    return None


def filter_and_validate_retrieval(
    candidates: List[Dict[str, Any]],
    query: str,
    standard: Optional[StandardRecord] = None,
    dense_threshold: float = config.DENSE_RELEVANCE_THRESHOLD,
    expected_course_id: Optional[str] = None
) -> GuardrailResult:
    """Filter retrieved hybrid candidates using multi-signal relevance validation.

    Rules:
    1. Check dense similarity score from Qdrant (dense_score) against dense_threshold.
       (Note: Evaluates actual dense cosine similarity, NOT the RRF score).
    2. Check exact Standard ID (e.g. E5-PRO-VD-06) or significant technical keywords:
       If verbatim match in chunk text AND sparse_score > 0, accept as keyword evidence
       even if dense score is slightly below threshold.
    3. Sparse rank 1 alone is NEVER sufficient proof of relevance.
    4. Validate evidence provenance (document_version, page_number for PDFs, course_id).
    5. Returns NO_RELEVANT_EVIDENCE_FOUND when no candidates pass.
    6. Non-Proof Invariant: Tags evidence as 'retrieved_candidate', NOT proof of full coverage.
    """
    if not candidates:
        return GuardrailResult(
            is_valid=True,
            status=config.EVIDENCE_NO_MATCH_SENTINEL,
            data=[],
            details={"evaluated_count": 0, "accepted_count": 0, "query": query}
        )

    # Determine target standard ID if available
    target_standard_id = None
    if standard and standard.standard_id:
        target_standard_id = standard.standard_id.strip()
    else:
        query_id = _extract_identifier_from_query(query)
        if query_id:
            target_standard_id = query_id.strip()

    eval_segments: List[str] = []
    if standard:
        for seg in (standard.description, standard.title, standard.concept, standard.subconcept):
            if seg and seg.strip():
                eval_segments.append(seg.strip())
    if not eval_segments and query:
        eval_segments.append(query)

    query_eval_text = " ".join(eval_segments)
    std_terms = _extract_significant_terms(query_eval_text)
    std_phrases = _extract_significant_phrases(query_eval_text)

    accepted_candidates: List[Dict[str, Any]] = []

    for candidate in candidates:
        # 1. Evidence & Provenance check
        is_prov_valid, prov_err = validate_evidence_provenance(candidate)
        if not is_prov_valid:
            logger.warning(f"Discarding candidate due to provenance failure: {prov_err}")
            continue

        payload = candidate.get("payload", {})
        if expected_course_id is not None:
            cand_course = str(payload.get("course_id", "")).strip()
            if cand_course != expected_course_id.strip():
                logger.warning(
                    f"Discarding cross-course candidate (expected '{expected_course_id}', got '{cand_course}')."
                )
                continue

        dense_score = candidate.get("dense_score")
        sparse_score = candidate.get("sparse_score")
        sparse_rank = candidate.get("sparse_rank")
        chunk_text = payload.get("chunk_text", "")
        chunk_lower = chunk_text.lower()
        chunk_words = set(re.findall(r"\b[a-z]{3,}\b", chunk_lower))

        is_relevant = False
        relevance_reason = ""

        # 2. Dense Semantic Signal Check
        if dense_score is not None and dense_score >= dense_threshold:
            is_relevant = True
            relevance_reason = f"dense_semantic_match (score={dense_score:.4f} >= {dense_threshold:.2f})"

        # 3. Exact Standard ID / Technical Keyword Match Fallback
        if not is_relevant and target_standard_id:
            # Check if official standard ID appears verbatim in chunk text
            if target_standard_id.lower() in chunk_lower:
                if sparse_score is not None and sparse_score > 0:
                    is_relevant = True
                    relevance_reason = f"exact_standard_id_match ({target_standard_id})"

        # 4. Safe Hybrid Sparse & Dynamic Key-Term Overlap Match
        # Evaluates: positive sparse score, meaningful dynamic term/phrase overlap, safe dense floor
        if not is_relevant and sparse_score is not None and sparse_score > 0:
            matched_terms = [
                t for t in std_terms
                if t in chunk_words or (len(t) >= 5 and t in chunk_lower)
            ]
            matched_phrases = [phrase for phrase in std_phrases if phrase in chunk_lower]

            is_meaningful_overlap = (
                (bool(matched_phrases) and len(matched_terms) >= 2) or
                len(matched_terms) >= 3 or
                (len(matched_terms) >= 2 and sparse_rank is not None and sparse_rank <= 5)
            )
            dense_floor_ok = (dense_score is None) or (dense_score >= 0.25)

            if is_meaningful_overlap and dense_floor_ok:
                is_relevant = True
                relevance_reason = f"hybrid_sparse_keyword_match (sparse_rank={sparse_rank}, terms={matched_terms[:3]})"

        # 5. Sparse Rank 1 Insufficiency Rule
        # If candidate has sparse_rank == 1 but failed dense threshold, exact ID, and key-term overlap:
        if not is_relevant and sparse_rank == 1:
            logger.info(
                f"Candidate point '{candidate.get('point_id')}' had Sparse Rank 1 but failed "
                f"dense threshold ({dense_score} < {dense_threshold}), lacked exact ID match, and "
                f"lacked meaningful standard term overlap. Discarding."
            )
            # Stays is_relevant = False

        # 5. Non-Proof Guardrail Tagging
        if is_relevant:
            # Create a clean shallow copy to avoid mutating cache
            accepted_item = dict(candidate)
            accepted_item["is_relevant"] = True
            accepted_item["relevance_reason"] = relevance_reason
            accepted_item["evidence_status"] = "retrieved_candidate"
            # Explicit Non-Proof Invariant:
            # Retrieval similarity score or RRF rank does NOT constitute proof that the course fully covers the standard.
            accepted_item["coverage_proof"] = False
            accepted_candidates.append(accepted_item)

    if not accepted_candidates:
        return GuardrailResult(
            is_valid=True,
            status=config.EVIDENCE_NO_MATCH_SENTINEL,
            data=[],
            details={
                "evaluated_count": len(candidates),
                "accepted_count": 0,
                "dense_threshold": dense_threshold,
                "query": query,
                "target_standard_id": target_standard_id
            }
        )

    return GuardrailResult(
        is_valid=True,
        status="PASSED",
        data=accepted_candidates,
        details={
            "evaluated_count": len(candidates),
            "accepted_count": len(accepted_candidates),
            "dense_threshold": dense_threshold,
            "query": query
        }
    )

